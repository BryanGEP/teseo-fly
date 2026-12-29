# Motor de prueba en GPU (PyTorch + CUDA)

**No es el motor oficial.** El oficial sigue siendo `src/teseo/motor.py`
(Brian2 cpp_standalone en CPU, WSL). Esto es una reimplementación aparte del
LIF de Shiu et al. (2024) para ver si una GPU da los mismos resultados
estadísticos y cuánto más rápido.

- Código: `experiments/gpu/` (`motor_gpu.py`, `preparar_gpu.py`,
  `correr_gpu.py`, `comparar_gpu.py`, `semillas_cpu.py`).
- Prueba: `tests/test_motor_gpu.py` (venv de GPU).
- Resultados: `results/gpu/` (`veredicto.json`, `validacion.csv`,
  `validacion_condiciones.csv`, `tasas_neurona.json`, `banco.csv`).
- Hardware: RTX 5080 (16 GB), PyTorch 2.9.1 + CUDA 12.8 en un venv aparte
  (`/root/teseo-fly/.venv-gpu`). La 2.11 no se pudo instalar porque depende
  de pypi.nvidia.com, que no respondía.

## Cómo funciona

Mismo dt (0,1 ms), parámetros, refractario (22 pasos), retardo (18 pasos) y
estímulo Poisson que el motor de Brian2. Integración exacta del sistema
lineal; pesos dispersos en CSR por presináptica; los spikes se reparten solo
desde las neuronas que dispararon, a un búfer circular de 18 pasos. Un lote
son B ensayos a la vez, cada uno con su condición y su configuración de
neuronas. `torch.compile` fusiona la actualización de las neuronas.

Trampa de instalación: `torch.compile` falla en WSL si el PATH incluye el de
Windows, porque encuentra un `nvcc` que no puede ejecutar. Los scripts corren
con un PATH limpio (`/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`).

## El fallo de la primera versión: el periodo refractario

La primera validación falló claramente. La mosca original en GPU quedaba a
`distancia_ref` **8,0** de las réplicas de CPU (la línea base es 0,85), aunque
las réplicas de GPU entre sí estaban a 0,81–0,87: la GPU era consistente
consigo misma pero distinta de la CPU.

- **Síntoma:** las neuronas estimuladas disparaban igual en los dos motores,
  pero las siguientes capas disparaban de más con estímulos fuertes. Con
  azúcar a 150 Hz: primer orden +19 %, resto del cerebro +39 %, total +23 %
  (16 816 Hz frente a 13 646 Hz).
- **No era la precisión:** en float64 daba lo mismo (16 917 Hz).
- **Causa**, encontrada leyendo el C++ que genera Brian2: como `g` y `v` son
  "unless refractory", la sinapsis se compila como `if(not_refractory) g += w`
  (y el estímulo como `if(not_refractory) v += w_poi`), y el umbral pone
  `not_refractory = false` en la neurona que acaba de disparar. Es decir, las
  entradas que llegan a una neurona refractaria **se descartan**, también en
  el mismo paso en que dispara. El motor GPU las sumaba siempre, así que la
  red recibía más entrada de la debida.
- **Arreglo:** sumar las entradas solo si la neurona no está refractaria y no
  acaba de disparar. Con eso, azúcar a 150 Hz da 13 625 Hz frente a 13 646 Hz
  (correlación por neurona 0,9999).

Revisión del resto del C++ (`main.cpp` y los code objects): orden por paso
integración → umbral de neuronas → umbral del estímulo → monitor → envío
recurrente → entrega recurrente → envío del estímulo → entrega del estímulo →
reinicio; retardo `(int)(1,8 ms / 0,1 ms + 0,5)` = 18 pasos; reinicio
`v = v_rst + (v − v_rst)·int(modo ≥ 4); g = g·int(modo ≠ 0)`. Todo coincide
con el motor GPU corregido. Las neuronas reemplazadas (refractario 0) reciben
entradas como las originales, salvo en el paso en que disparan.

**Prueba automática** (`tests/test_motor_gpu.py`): red determinista de 2
neuronas (la 0 estimulada con probabilidad 1 por paso; la 1 la recibe con
retardo de 18 pasos y refractario de 22), comparada con una referencia
escalar que copia el C++ línea por línea. Con la guarda la neurona 1 dispara
6 veces; sin ella, 9. El motor corregido da 6; el viejo daba 9. Un segundo
caso (unidad de reemplazo que dispara siempre) solo comprueba equivalencia:
no distingue el fallo.

## Validación del motor corregido

Criterio fijado por el usuario **antes** de ver los datos del motor
corregido, y escrito en `comparar_gpu.py veredicto` sin ajustarlo después:

- **(a)** la original en GPU, a distancia_ref < 1,0 de las réplicas de CPU y
  comparable a la línea base;
- **(b)** cada mosca reemplazada, con el mismo veredicto que en CPU y una
  diferencia que no supere la que hay entre semillas en CPU ("indecisa" si
  CPU misma cambia de veredicto entre semillas);
- **(c)** sin sesgo de tasa en ninguna de las 32 condiciones.

Para (b) hizo falta correr cada mosca reemplazada 2 veces más en CPU
(`semillas_cpu.py`, 8 moscas completas, ~37 min): en el barrido cada semilla
cambia también qué neuronas se reemplazan, así que no existía la variación
entre semillas de una misma mosca.

### (a) Pasa

Las 3 réplicas originales en GPU quedan a 0,92, 0,88 y 0,87 de las réplicas
de CPU (línea base de CPU 0,82–0,89; tope fijado 0,99). Entre sí, 0,84–0,87.

### (b) Pasan las 4

| mosca | GPU | CPU, 3 semillas | GPU − mediana CPU | mayor diferencia entre semillas de CPU |
|---|---|---|---|---|
| silenciada, 1 % | 11,23 | 11,18 · 10,64 · 11,00 | +0,23 | 0,54 |
| (c), 5 % | 6,85 | 6,67 · 6,02 · 6,21 | +0,64 | 0,65 |
| las 10 anteriores a la crítica | 0,90 | 0,88 · 0,88 · 0,91 | +0,02 | 0,02 |
| CB4058 sola | 1,41 | 1,39 · 1,37 · 1,33 | +0,04 | 0,06 |

Todas en el mismo lado del umbral que en CPU. Pero (c) al 5 % pasa muy justa,
y en 3 de las 4 la GPU queda por encima del máximo de CPU. Ver la
comprobación extra abajo.

### (c) Falla formalmente en una condición: alarma explicada

Tasa total por condición (todas las neuronas y solo las no estimuladas),
media de 3 semillas de GPU frente a 3 de CPU. El criterio marca sesgo si la
diferencia supera el 1 % y además la mayor diferencia entre las 3 semillas de
CPU.

- 31 de 32 condiciones pasan; las diferencias van de −3,1 % a +1,7 %.
- **Agua a 200 Hz falla:** +1,4 % (todas) y +2,3 % (no estimuladas), con un
  margen de solo 33 Hz (0,8 %) entre las 3 semillas de CPU.
- Prueba de signo sin sesgo sistemático: 20 y 22 condiciones positivas de 32.

**Causa buscada:** se corrió agua a 200 Hz con 10 semillas nuevas en cada
motor (20 ensayos de 1 s cada una), tasa total de las no estimuladas:

| | media | rango entre semillas | DE |
|---|---|---|---|
| CPU | 3 987 Hz | 3 842 a 4 132 Hz | 75 |
| GPU | 3 984 Hz | 3 933 a 4 033 Hz | 39 |

La diferencia es −0,08 %: no hay sesgo. El fallo vino del margen: con 3
semillas la CPU varió 33 Hz; con 10 varía 290 Hz, y el valor de GPU que dio la
alarma (4 038 Hz) cae dentro de ese rango.

**Decisión (del usuario):** validación **aprobada con una alarma explicada**.
El criterio no se cambió; el fallo formal queda registrado aquí.

**Punto a vigilar:** en esa condición la GPU varía menos entre semillas que la
CPU (DE 39 frente a 75; razón de varianzas 3,7, p ≈ 0,06 con 10 semillas por
lado). No es concluyente, pero si se confirmara, la GPU subestimaría la
variabilidad entre semillas, y eso afectaría a la línea base y al umbral de
identidad.

### Tasas por neurona

Sobre las ~1 600 neuronas activas en alguna corrida, 32 condiciones: GPU
frente a CPU da Pearson 0,9997 y percentil 95 de |diferencia| 0,90 Hz, igual
que CPU frente a CPU (0,9997 y 0,90 Hz) y GPU frente a GPU (0,9997 y
0,80–0,90 Hz). Razón de tasa media GPU/CPU 0,999.

## Velocidad

Una mosca completa = 32 condiciones × 20 ensayos de 1 s = 640 ensayos. La
GPU se midió con la CPU sin otra carga.

| motor | lote | s por mosca completa | memoria de GPU |
|---|---|---|---|
| GPU | 1 | ~2 800 | 0,18 GB |
| GPU | 8 | ~640 | 0,26 GB |
| GPU | 32 | ~170 | 0,56 GB |
| GPU | 128 | ~135 (138–146 en las corridas reales de validación) | 1,7 GB |
| GPU | 320 | ~131 | 4,1 GB |
| GPU | 640 | ~131 | 7,9 GB |
| CPU, 12 procesos | — | ~250–300 | — |

- La GPU es **unas 2 veces más rápida** que la CPU con sus 12 procesos.
- **Lote recomendado: 128.** Pasar a 320 o 640 gana ~3 % y multiplica la
  memoria por 2,4–4,6. Con 128 caben 5 lotes por mosca completa.
- Las dos pueden correr a la vez (GPU y CPU), lo que daría ~3 veces la
  velocidad de la CPU sola, si el disco y la memoria lo aguantan (no medido).
- Las moscas con reemplazos son algo más lentas en GPU (~5 %) por las reglas
  aleatorias.

## Comprobación extra de (b): no se detecta sesgo

En la tabla (b), 3 de las 4 moscas reemplazadas quedaban en GPU por encima del
máximo de CPU. Para ver si eso era un sesgo, se corrieron "(c), 5 %" y
"CB4058 sola" con **5 semillas nuevas en cada motor**, cambiando solo la
semilla de simulación (mismas neuronas reemplazadas y mismos parámetros).
Script: `experiments/gpu/sesgo_b.py`; resultado: `results/gpu/sesgo_b.json`.

**Regla, fijada antes de correr** (y subida al repositorio antes de lanzar):
diferencia de medias GPU − CPU en distancia_ref con su intervalo del 95 % de
Welch; sesgo si algún intervalo excluye el 0; sin agregar semillas después.

| mosca | media GPU | media CPU | GPU − CPU | IC 95 % | ancho |
|---|---|---|---|---|---|
| (c), 5 % | 6,34 | 6,06 | +0,27 (+4,5 %) | −0,19 a +0,74 | 0,94 |
| CB4058 sola | 1,42 | 1,40 | +0,01 (+1,0 %) | −0,04 a +0,07 | 0,11 |

Semillas, distancia_ref:
- (c), 5 %: GPU 6,24 · 6,45 · 6,45 · 6,55 · 5,99; CPU 6,24 · 6,00 · 5,70 · 6,60 · 5,77.
- CB4058 sola: GPU 1,46 · 1,36 · 1,43 · 1,45 · 1,38; CPU 1,41 · 1,41 · 1,39 · 1,38 · 1,42.

**Veredicto: no se detecta sesgo.** Los dos intervalos incluyen el 0. Pero 5
semillas no descartan uno pequeño:
- En "(c), 5 %" el intervalo admite desde −0,19 hasta **+0,74** (hasta un
  +12 %). Las dos medias siguen del lado positivo, como en la tabla (b). Lejos
  del umbral, eso no cambia ningún veredicto, pero sí movería las curvas de
  distancia de la Fase 3 si se mezclaran moscas de CPU y GPU.
- En "CB4058 sola", que está cerca del umbral, el intervalo admite hasta
  +0,07. Ninguna de las 10 corridas cae bajo 1,0.

Sobre el punto a vigilar de la varianza: aquí no se repite. En "CB4058 sola"
la GPU varía **más** que la CPU entre semillas (DE 0,043 frente a 0,017), y en
"(c), 5 %" algo menos (0,22 frente a 0,37). Junto con agua a 200 Hz (GPU DE 39
frente a 75), no hay un patrón consistente; con tan pocas semillas parece
ruido, pero no está descartado.

**Recomendación para la Fase 3:** la GPU se puede usar, pero sin mezclar en
una misma comparación moscas corridas en CPU y en GPU. Las líneas base, las
réplicas y las moscas reemplazadas de un experimento deberían salir del mismo
motor.
