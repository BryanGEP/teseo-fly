# Fase 1A: velocidad (numpy-Windows vs. C++ compilado en WSL)

Fecha: 2026-11-24

## Resumen

| Medición | numpy · Windows | cpp_standalone · WSL | Aceleración |
|---|---|---|---|
| 1 ensayo de 1 s, 1 proceso (solo simulación, mediana de 3) | 13,7 s | **1,9 s** | 7,2× |
| 1 ensayo de 1 s, incluyendo compilar y cargar datos | 13,7 s | ~4,4 s | 3× |
| Barrido rápido (20 frec. × 10 × 250 ms = 200 ensayos) | 289 s (5 proc.) | **27 s** (12 proc.) | 10,7× |
| Barrido completo de la Fase 0 (20 × 30 × 1 s = 600 ensayos) | 2 867 s = 47,8 min (5 proc.) | **169 s = 2,8 min** (12 proc.) | 17× |
| RAM pico por proceso de simulación | 2,6 GB | **0,66 GB** (binario) + 3 GB una sola vez (orquestador Python) | 4× menos |
| Procesos en paralelo | 5 (limita la RAM) | 12 (óptimo medido; limita el ancho de banda de memoria) | |

El modo compilado queda como predeterminado (`backend="auto"`): se usa siempre que
haya `g++`, es decir en WSL/Linux. En Windows sin compilador se usa numpy.

## Qué se probó

1. **numpy en WSL:** 13,6 s por ensayo, igual que en Windows. WSL por sí solo no acelera nada.
2. **cython (runtime):** 29 s por ensayo con la caché caliente y 46 s la primera vez.
   **Es más lento que numpy.** Cada ensayo reconstruye el modelo (14,7 M sinapsis) en
   Python y luego paga la sobrecarga de llamar a código compilado en cada paso. Descartado.
3. **cpp_standalone:** todo el modelo se genera como C++ y se compila a un binario.
   - Se compila **una vez** por conjunto de neuronas estimulables (~2–3 s).
   - Cada ensayo ejecuta el binario y cambia por línea de comandos (`run_args` de
     Brian2) las tasas de estímulo, los refractarios y los pesos (para silenciar).
   - La semilla se lee de la variable de entorno `TESEO_SEMILLA`, mediante código
     inyectado en el `main.cpp` generado.
   - Los ensayos se lanzan en paralelo como procesos del binario (`teseo.motor`).

## Escalamiento con el número de procesos (cpp_standalone, ensayos de 1 s)

| Procesos | s/ensayo efectivo | s por ensayo individual |
|---|---|---|
| 1 | 2,00 | 2,00 |
| 4 | 0,54 | 2,18 |
| 8 | 0,32 | 2,55 |
| **12** | **0,30** | 3,57 |
| 16 | 0,37 | 5,97 |
| 24 | 0,53 | 12,8 |
| 30 | 0,75 | 22,6 |

Con 30 procesos la RAM usada es solo ~20 GB (cabe en los 24,7 GB de WSL), así que
la caída a partir de 12 **no** es por RAM. Probablemente se debe al ancho de banda
de memoria, porque la propagación de spikes recorre 14,7 M sinapsis por paso. A
eso se suma que el i9-14900KF tiene 8 núcleos P y 16 E. Por eso el modo compilado
usa como máximo 12 procesos (`TOPE_PROCESOS` en `teseo/simulacion.py`).

## Equivalencia de resultados

La estimulación no es idéntica en código. Shiu usa un `PoissonInput` por neurona
estimulada, con la tasa fija al compilar. El motor compilado usa un `PoissonGroup`
conectado 1:1, para poder cambiar la tasa sin recompilar. El proceso estocástico
es el mismo (Bernoulli con p = tasa·dt por paso, sumado a `v`), pero los números
aleatorios se consumen en otro orden. Por eso, con la misma semilla, la
equivalencia es **estadística, no bit a bit**.

Dato curioso: compilando el modelo *tal cual* (con `PoissonInput`), cpp_standalone
reproduce **exactamente** los mismos spikes que numpy en Windows con la misma
semilla (MN9 = 80, 13 698 spikes en total). El generador aleatorio de Brian2 es
el mismo en ambos backends.

Prueba: tasas de MN9 por ensayo, numpy-Windows vs. standalone-WSL, misma semilla
base. Prueba de permutación por frecuencia (20 000 permutaciones) con corrección
de Holm (`results/fase1/velocidad/comparacion_*.csv`):

| Protocolo | Frecuencias con diferencia significativa (Holm) | Dif. máx. de medias | |d| máx. | r entre medias |
|---|---|---|---|---|
| 1 s × 30 | **0 de 20** (p_Holm mín. = 0,25) | 3,2 Hz | 0,67 | 0,9994 |
| 250 ms × 10 | **0 de 20** (p_Holm mín. = 1,0) | 8,8 Hz | 0,97 | 0,992 |

Las diferencias tienen el tamaño esperado por azar. En el protocolo completo, una
de 20 frecuencias tiene p sin corregir < 0,05, justo lo esperado con α = 0,05. No
significativo no es lo mismo que demostrar equivalencia, pero con 30 ensayos el
error estándar de la diferencia es ~1,3 Hz y la diferencia más grande es de 3,2 Hz.

![](../results/fase1/velocidad/velocidad_equivalencia.png)

## Problemas encontrados

1. **No había Ubuntu en WSL.** La distro existente (`salad-enterprise-linux`) no
   acepta sesiones. Se instaló `Ubuntu-24.04` (con permiso) más `build-essential`, y
   uv + Python 3.11 dentro de Ubuntu.
2. **`time.time()` salta en WSL** cuando se resincroniza el reloj con Windows. Llegó a
   reportar una compilación de **−6 s**. Todo se mide ahora con `time.perf_counter()`.
3. **`device.build()` ignora el `directory` de `set_device(..., build_on_run=False)`**
   y compila en `./output`. Hay que pasárselo a `build()` explícitamente.
4. **`PoissonInput` no admite tasas variables** en tiempo de ejecución, de ahí el `PoissonGroup`.
5. **Leer datos desde `/mnt/c` es lento,** así que los datos viven en el disco Linux
   (`TESEO_DATOS=/root/teseo-fly/data`) y el código se ejecuta desde el repo de Windows.

## Cómo reproducir

Ver la sección "Correr en WSL (modo rápido)" del README.

```bash
# Windows
.venv/Scripts/python experiments/fase1_velocidad.py medir --backend numpy --etiqueta numpy_windows --n-proc 5 --completo-desde-fase0
# WSL
python experiments/fase1_velocidad.py medir --backend standalone --etiqueta standalone_wsl --completo
# cualquiera
python experiments/fase1_velocidad.py comparar numpy_windows standalone_wsl
```
