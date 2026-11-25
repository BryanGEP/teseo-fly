# Fase 0 — Base y reproducción azúcar → MN9

Fecha: 2026-11-24

## Qué se hizo

- Revisión del repo de Shiu et al. (`external/Drosophila_brain_model`, commit `91bdd1e`).
  - `model.py`: LIF con sinapsis exponencial (`g`), `t_mbr` = 20 ms, `w_syn` = 0,275 mV
    por sinapsis, retardo 1,8 ms. La activación usa `PoissonInput` con peso
    `w_syn × 250`, suficiente para que cada evento Poisson produzca un spike.
  - La neurona *i* de Brian2 es la fila *i* de `completeness_630.csv`. La
    conectividad (`Excitatory x Connectivity`) ya trae el signo según el neurotransmisor.
  - **No fija semilla aleatoria.** Lo resolvemos en `src/teseo/simulacion.py`.
  - Cada ensayo reconstruye el modelo completo desde disco (~0,6 s, despreciable).
- Reproducción del barrido de frecuencias de la Fig. 1 del paper: 21 GRN de azúcar
  (lado derecho) a 10–200 Hz, 30 ensayos de 1 s, parámetros originales sin cambios.

## Resultado

![](../results/fase0/azucar_mn9.png)

| GRN azúcar [Hz] | 30 | 40 | 50 | 60 | 80 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| MN9 [Hz] (media ± DE) | 0,5 ± 0,9 | 5,0 ± 3,4 | 20,3 ± 5,9 | 36,4 ± 6,3 | 57,1 ± 4,3 | 67,1 ± 5,0 | 82,7 ± 4,9 | 94,0 ± 4,8 |

- MN9 no responde a ≤ 20 Hz, tiene un umbral entre 30 y 50 Hz, sube con fuerza
  hasta ~80 Hz y después se satura poco a poco. Es la relación sigmoidea que
  describe el paper: la activación de azúcar recluta MN9 de forma dependiente
  de la frecuencia.
- La MN9 contralateral responde con la misma forma, pero satura más bajo (~63 Hz a 200 Hz).
- El número de neuronas activas (≥ 1 Hz, **incluye las 21 estimuladas**) pasa de 27 a
  ~390. Coincide con el "~400 neuronas activas" que menciona `example.ipynb`.
- Control cruzado: un ensayo aislado a 150 Hz (semilla 0) dio 80 spikes en MN9
  y ~13 700 spikes totales, equivalente a ~411 000 en 30 ensayos. El notebook
  original dice "más de 400 000".
- **Pendiente:** comparar número por número contra los datos crudos del paper
  (archivo de varios GB en https://doi.org/10.17617/3.CZODIW, `fig_1d_rate.csv`).
  Por ahora la comparación es solo de forma y orden de magnitud.

## Tiempos y máquina

| | |
|---|---|
| CPU | Intel Core i9-14900KF (24 núcleos / 32 hilos) |
| RAM | 32 GB (~17 GB libres al correr) |
| GPU | RTX 5080 16 GB (no la usa Brian2 con este backend) |
| Backend Brian2 | `numpy` (no hay compilador MSVC de C++ instalado) |
| 1 ensayo de 1 s, 1 proceso | ~13 s de pared (0,6 s construir + 13 s simular) |
| RAM por proceso | ~2,6 GB pico |
| Barrido completo (600 ensayos, 5 procesos) | **47,8 min** de pared |
| Costo efectivo en paralelo | ~24 s de CPU por segundo simulado |

El cuello de botella es la RAM, no la CPU: con 32 GB caben ~5–7 procesos. En
paralelo cada ensayo tarda casi el doble que solo. Lo más probable es que sea
contención por ancho de banda de memoria (14,7 M sinapsis por proceso).

**No hace falta acortar la simulación.** 1 s por ensayo es viable. Para iterar
rápido en las fases siguientes, propongo:

- `--t-run 250 --n-run 10`: ~16 × más barato. El transitorio inicial es de
  unos pocos ms (retardo 1,8 ms, `t_mbr` 20 ms), así que 250 ms bastan para
  estimar tasas, aunque con más varianza.
- Guardar la versión de 1 s × 30 para las corridas "oficiales".

## Problemas encontrados

1. **brian2 2.9.0 no importa con numpy ≥ 2.4** (`AttributeError: ndarray.ptp`).
   Solución: `numpy==2.2.6`. También fijamos `pandas<3` por los cambios de copy-on-write.
2. **Sin compilador C++** en Windows: Brian2 no puede usar `cython`/`cpp_standalone`.
   Fijamos `prefs.codegen.target = "numpy"` explícitamente; si no, intenta compilar
   en cada ensayo y falla.
3. **git convierte LF→CRLF** los CSV del submódulo en Windows, lo que cambia su
   SHA-256. `data/descargar_datos.py` normaliza los saltos de línea antes de verificar.
4. No había Python 3.11 instalado. Se instaló con `uv python install 3.11`, sin
   tocar los Python 3.12/3.14 del sistema.

## Opciones para acelerar (no aplicadas)

- Instalar **Visual Studio Build Tools (C++)** para usar el backend `cython`: hay
  VS Community 2026, pero sin la carga de trabajo de C++.
- Correr en **Docker/WSL** (ya están instalados) con gcc y `cpp_standalone`.
  Suele ser bastante más rápido que numpy; falta medirlo.
- Brian2CUDA / GeNN para la RTX 5080, que requieren CUDA toolkit.
