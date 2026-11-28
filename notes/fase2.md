# Fase 2 — Reemplazos graduales (piloto)

Pregunta: si reemplazamos una fracción creciente de neuronas del modelo de
Shiu et al. (2024) por versiones simplificadas, ¿cuándo deja la batería de
comportamientos de ser "la misma mosca"?

Métrica principal: `distancia_z` (rms z sobre ~2 200 características activas
de la batería) contra la mosca original. También `distancia_max`, el máximo
de la rms z de cada prueba de la batería: un daño concentrado en un solo
circuito no se diluye. Umbral de "misma mosca": 1,0.

**Cambio durante el análisis:** `distancia_z` premia a las moscas ruidosas
(ver Paso 3), así que se añadió `distancia_ref`, que usa solo la varianza de
la original. Las conclusiones de abajo se apoyan en las dos métricas, y se
recomienda `distancia_ref` como principal desde ahora.

**En una frase:** la mosca deja de ser "la misma" al reemplazar menos del 1 %
de las neuronas (unas decenas de las ~1 000 que de verdad se usan en la
batería). Ningún nivel de simplificación aguanta más. Pasado el umbral, la
binaria es la que mejor resiste el reemplazo masivo y la de tasa la que mejor
resiste el reemplazo pequeño y disperso.

Código: `src/teseo/motor.py`, `src/teseo/reemplazo.py`, `experiments/fase2_teseo.py`.
Resultados: `results/fase2/`.

---

## Paso 0 — Pendientes de la Fase 1

**Línea base con 12 réplicas** (la mosca original con 12 semillas distintas,
66 pares):

| Modo | Batería | distancia_z | distancia_max | Pearson | clasificador |
|---|---|---|---|---|---|
| completo | 20 ensayos × 1 s | 0,754–0,918 (mediana 0,840) | 0,793–1,087 (0,928) | 0,999–1,000 | 0,32–0,69 |
| rápido | 10 ensayos × 0,5 s | 0,737–0,961 (0,837) | 0,758–1,374 (0,951) | 0,996–0,998 | — |

`distancia_ref` (añadida en el Paso 4, ver abajo): pares 0,77–0,97 en modo
completo y 0,75–1,04 en modo rápido.

- `distancia_z`: el umbral 1,0 queda por encima de todos los pares, en ambos modos.
- `distancia_max` (nueva en `identidad.py`): en modo completo, 1,0 ya es
  marginal (algunos pares llegan a 1,09). En modo rápido es ruidosa (hasta 1,37):
  ahí, un cruce de 1,0 en el máximo **no basta** para decir que la mosca cambió.
  Para el máximo conviene un umbral ~1,4 en modo rápido o usar el modo completo.

Detalle: `linea_base_{completo,rapido}.json` y `linea_base_*_pares.csv`.

## Paso 1 — Neuronas de reemplazo

### Implementación (sin recompilar)

Los cuatro niveles son viables en modo standalone sin recompilar. Una sola
compilación del modelo tiene, por neurona, un modo entero y dos parámetros
(`modo_i`, `a_r`, `b_r`, pasados como argumentos de ejecución). El umbral es:

```
(modo_i == 0 and v > v_th)                                        # original LIF
or (modo_i == 1 and rand() < clip(a_r·g/mV + b_r, 0, 1e5)·Hz·dt)  # tasa / congelada
or (modo_i == 2 and g > a_r·mV and rand() < b_r·Hz·dt)            # binaria
```

y `modo_i == 3` no dispara nunca (silenciada). Con `modo_i = 0` el binario da
trenes **bit a bit idénticos** al modelo original de la Fase 1, comprobado.

Decisión de diseño: la "entrada sináptica" de una neurona reemplazada es su
conductancia `g` (suma de pesos sinápticos filtrada con tau = 5 ms). En las
neuronas originales `g` no se reinicia al disparar; en las reemplazadas
tampoco, así que `g` es la entrada pura. Para el ajuste, un binario aparte de
"registro" acumula `ent_sum` en cada sinapsis.

Optimización: Brian carga para las 127 400 neuronas, en cada paso, todas las
variables del umbral. Por eso los parámetros se guardan compactos (float32 /
int8) y el registro va en otro binario. Así el costo pasó de 17,7 a 6,2 s por
ensayo con 12 procesos.

### Ajuste (`ajustar`)

Datos: una corrida de "registro" de la mosca original (32 condiciones ×
20 ensayos) con la tasa media y la entrada media por neurona y condición, más
el punto de reposo (0, 0).

| Nivel | Modelo | Ajuste |
|---|---|---|
| tasa | Poisson, λ = max(0, g·ent + b) | regresión ReLU por conjuntos activos |
| binaria | Poisson a r si ent > θ, si no 0 | mejor escalón (mín. error cuadrático) |
| congelada | Poisson a su tasa media en la batería | media de las 32 condiciones |
| silenciada | no dispara | — |

Hallazgo clave: **solo 1 068 de 126 021 neuronas elegibles (0,85 %) disparan
en la batería.** Las demás quedan igual en los tres niveles con modelo
(no disparan) y son indistinguibles de silenciadas *para esta batería*.
Ajuste ReLU en las activas: R² mediana 0,98 (p10 0,27; 74 % > 0,9).
Activas por clase: central 803, sin anotar 213, ascending 27, otras 25.

Limitación conocida: el ajuste usa medias por condición, pero la neurona
aplica la regla a `g(t)` instantánea. Como la ReLU es convexa, las
fluctuaciones sesgan la tasa hacia arriba cerca del umbral (desigualdad de
Jensen). La binaria y la congelada no capturan la dinámica temporal.

### Validación con 1 neurona (modo completo; `validacion_1_neurona.csv`)

| Neurona | Tasa media | tasa | binaria | congelada | silenciada |
|---|---|---|---|---|---|
| aleatoria (no dispara) | 0 Hz | 0,84 / 0,94 | 0,84 / 0,94 | 0,85 / 0,95 | 0,82 / 0,90 |
| aleatoria activa | 0,4 Hz | 0,81 / 0,88 | 0,84 / 0,92 | 0,86 / 0,94 | 0,82 / 0,90 |
| hub (grado 19 641, no dispara) | 0 Hz | = aleatoria | = | = | = |
| la más activa | 58 Hz | **0,88 / 0,98** | 1,12 / 1,48 | 1,78 / 2,50 | 3,30 / 4,91 |

(distancia_z / distancia_max; línea base 0,75–0,92 / 0,79–1,09)

- Con una neurona típica, los 4 niveles quedan dentro de la línea base. ✅
- Con la neurona más activa (720575940629888530, central), solo "tasa" queda
  dentro de la línea base. Las otras rompen las pruebas de **azúcar y agua**
  (las de sonido, JO, no cambian). Una sola neurona importante basta para
  romper la mosca, y el modelo de tasa sí la sustituye bien.

## Paso 2 — Órdenes de reemplazo

**Excluidas siempre:** las 206 neuronas de estímulo de la batería (azúcar,
amargo, agua, IR94e, JO) y las 1 173 salidas medidas (descendentes +
motoneuronas, con aBN1 y MN9 contralateral). Quedan 126 021 elegibles. Así la
batería mide siempre lo mismo y solo cambia el "interior".

| Orden | Definición |
|---|---|
| aleatorio | permutación con semilla |
| hubs_primero | grado (n.º de filas de conexión de entrada + salida) descendente, empates al azar |
| hubs_al_final | grado ascendente |
| por_region | por `super_class` de FlyWire (optic → … → central). **No hay anotación de neuropilo** en los datos v630/v783 disponibles, así que `super_class` es una aproximación gruesa |

El piloto usa solo aleatorio y hubs_primero, como se pidió.

Fracción de las 1 068 neuronas activas que cae en cada fracción reemplazada:

| Fracción | 1 % | 2 % | 5 % | 10 % | 20 % | 50 % |
|---|---|---|---|---|---|---|
| aleatorio (activas / % de la actividad total) | ~16 / 1 % | ~27 / 2 % | ~50 / 4 % | ~110 / 10 % | ~210 / 21 % | ~540 / 50 % |
| hubs_primero | 78 / 3 % | 139 / 9 % | 293 / 22 % | 559 / 51 % | 775 / 73 % | 1 029 / 98 % |

## Paso 3 — Barrido piloto (modo rápido)

4 niveles × 2 órdenes × 2 semillas × 9 fracciones (+ fracción 0) = 144 moscas.
Tiempo: 2,6 h (66 s por mosca de media; la estimación previa era 3,0 h).

Figuras: `distancia_vs_fraccion.png` (curvas con la banda de la línea base) y
`pruebas_vs_fraccion.png` (distancia por prueba). Datos: `barrido_piloto.csv`.

### Corrección de la métrica: `distancia_ref`

Al revisar el piloto apareció un problema: `distancia_z` divide entre la
varianza de **las dos** moscas, así que una candidata más ruidosa abarata su
propia distancia. La mosca con el interior reemplazado al 100 % por "tasa"
tiene una varianza entre ensayos ~57 veces mayor que la original
(153 frente a 2,7 Hz² de media), 3 veces más características activas y una tasa
media de salida 2,3 veces mayor. Aun así, en `distancia_z` parecía la mejor
(2,55), pero su Pearson contra la original es 0,64.

Por eso se añadió `distancia_ref` (en `identidad.py`): la misma rms z, pero
con la varianza de la referencia en ambos términos. Pregunta: "¿cabe la media
de B dentro de la variabilidad de la mosca original?". Su línea base es igual
a la de `distancia_z` (pares 0,75–1,04), así que el umbral 1,0 sirve igual.
**Se recomienda `distancia_ref` como métrica principal desde ahora.**
`distancia_max` tiene el mismo sesgo (usa las dos varianzas).

`distancia_ref` (media de las 2 semillas):

| Orden | Nivel | 1 % | 2 % | 5 % | 10 % | 20 % | 50 % | 100 % |
|---|---|---|---|---|---|---|---|---|
| aleatorio | tasa | 1,08 | 1,17 | 1,80 | 2,19 | 3,14 | 5,98 | 16,99 |
| aleatorio | binaria | 1,52 | 1,57 | 1,67 | 1,97 | 3,21 | 4,25 | 5,13 |
| aleatorio | congelada | 2,12 | 2,50 | 5,05 | 6,44 | 11,42 | 11,69 | 14,00 |
| aleatorio | silenciada | 3,64 | 3,85 | 2,84 | 4,83 | 8,88 | 12,26 | 18,07 |
| hubs_primero | tasa | 7,62 | 16,36 | 18,41 | 19,88 | 16,39 | 16,46 | 16,99 |
| hubs_primero | binaria | 1,27 | 2,27 | 4,18 | 4,45 | 4,99 | 5,27 | 5,13 |
| hubs_primero | congelada | 2,65 | 7,67 | 14,57 | 19,63 | 13,23 | 13,92 | 14,00 |
| hubs_primero | silenciada | 3,18 | 10,97 | 27,42 | 18,32 | 14,44 | 17,98 | 18,07 |

`distancia_z` original (para comparar):

| Orden | Nivel | 1 % | 2 % | 5 % | 10 % | 20 % | 50 % | 100 % |
|---|---|---|---|---|---|---|---|---|
| aleatorio | tasa | 0,99 | 1,08 | 1,41 | 1,58 | 1,96 | 2,54 | 2,55 |
| aleatorio | binaria | 1,21 | 1,19 | 1,31 | 1,46 | 2,15 | 3,46 | 4,04 |
| aleatorio | congelada | 1,48 | 1,67 | 2,51 | 3,19 | 4,56 | 5,99 | 7,92 |
| aleatorio | silenciada | 2,83 | 2,99 | 3,08 | 4,73 | 8,40 | 12,69 | 18,22 |
| hubs_primero | tasa | 1,31 | 3,15 | 2,25 | 2,47 | 2,63 | 2,70 | 2,55 |
| hubs_primero | binaria | 1,11 | 1,67 | 2,62 | 2,95 | 3,92 | 4,20 | 4,04 |
| hubs_primero | congelada | 2,26 | 5,51 | 6,47 | 6,04 | 6,60 | 7,75 | 7,92 |
| hubs_primero | silenciada | 2,87 | 8,96 | 15,41 | 14,86 | 14,79 | 18,17 | 18,22 |

## Paso 4 — Análisis

### Punto de Teseo (cruce del umbral 1,0; `puntos_teseo.csv`)

**Todas las curvas cruzan el umbral en ≤ 2,4 % de neuronas reemplazadas, y
casi todas antes del 1 %**, con cualquiera de las métricas. El piloto no tiene
fracciones entre 0 y 1 %, así que el valor interpolado (0,4–0,8 %) solo
significa "por debajo del 1 %".

| Nivel | aleatorio, ref (sem. 0 / 1) | aleatorio, z | hubs primero, ref | hubs primero, z |
|---|---|---|---|---|
| tasa | 0,5 % / 1,4 % | 0,6 % / 1,9 % | 0,4 % / 0,4 % | 0,5 % / 0,6 % |
| binaria | 0,4 % / 2,1 % | 0,5 % / 2,4 % | 0,5 % / 0,6 % | 0,6 % / 0,8 % |
| congelada | 0,4 % / 0,6 % | 0,5 % / 0,8 % | 0,4 % / 0,4 % | 0,4 % / 0,5 % |
| silenciada | 0,4 % / 0,7 % | 0,4 % / 0,7 % | 0,4 % / 0,4 % | 0,4 % / 0,4 % |

Escala: el 1 % aleatorio son ~16 neuronas *activas* y el 1 % de hubs son 78.
El 99 % del cerebro está callado en esta batería, así que "fracción de
neuronas totales" es una escala engañosa.

Umbral `distancia_ref` = 2, donde la jerarquía de niveles se ve mejor:

| Nivel | aleatorio (sem. 0 / 1) | hubs primero |
|---|---|---|
| tasa | 4 % / 13 % | 0,5 % |
| binaria | 0,9 % / 12 % | 1,6 % |
| congelada | 0,6 % / 2 % | 0,7 % |
| silenciada | 0,5 % / 2,8 % | 0,6 % |

### Cómo quedó cada nivel

- **tasa**: es el mejor en reemplazos pequeños y dispersos (aleatorio ≤ 20 %)
  y el único que sustituye bien a la neurona más activa. Pero **escala mal**:
  al reemplazar al 100 % el cerebro se vuelve hiperactivo y ruidoso
  (ref 17, casi igual que silenciar todo, 18). Con hubs primero falla de
  inmediato (ref 7,6 al 1 %). Causa probable: el sesgo de Jensen (la ReLU
  sobre `g(t)` fluctuante dispara más que el ajuste sobre medias) se amplifica
  en los lazos recurrentes entre neuronas reemplazadas.
- **binaria**: es la más robusta a gran escala. Con todo el interior
  reemplazado queda en ref ≈ 5, y con hubs primero es claramente la mejor
  (1,3 al 1 %). Satura porque el umbral corta la retroalimentación descontrolada.
- **congelada**: rompe pronto (el circuito pierde su dependencia del
  estímulo) y llega a ref ≈ 14.
- **silenciada**: lo peor en casi todo (18 al 100 %). Al 5 % aleatorio
  sale "mejor" que al 1 % (2,8 frente a 3,6): es ruido de 2 semillas sobre muy
  pocas neuronas activas (bandas anchas en la figura).

### ¿Transición brusca o degradación gradual?

- **Hacia el umbral 1,0: brusca.** Bastan unas decenas de neuronas activas
  (o una sola, si es la correcta; ver la validación) para salir de la línea base.
- **Después, con orden aleatorio: gradual.** La distancia crece de forma
  aproximadamente log-lineal con la fracción. El nivel tasa tiene un
  segundo quiebre entre 35 y 100 % (de 3,7 a 17): ahí aparece la inestabilidad
  colectiva.
- **Con hubs primero: un escalón y luego meseta.** Casi todo el daño ocurre
  entre 1 y 5 % (que ya contienen el 22 % de la actividad). Más allá del 10 %
  la curva no sube, e incluso baja un poco.

### ¿Qué prueba se rompe primero?

| Orden | Primera prueba en cruzar 1,0 |
|---|---|
| aleatorio | **azúcar / amargo** (circuito gustativo → MN9): primeras en 7 de 8 curvas (en la otra, agua, también gustativa) |
| hubs primero | **jo_todas** (circuito mecanosensorial/auditivo de JO): cruza en ~0,5 % en los 4 niveles. El gustativo aguanta hasta ~2 % con tasa/binaria |

Interpretación: el circuito gustativo depende de pocas neuronas muy activas
(como la de 58 Hz de la validación), así que cualquier muestreo al azar lo
toca pronto. El de JO pasa por neuronas de grado muy alto, y esas son las
primeras que reemplaza el orden por hubs.

Nota: en `distancia_max`, la prueba de agua ya aparece "rota" en la fracción 0
de la semilla 0, porque en modo rápido esa réplica da 1,0–1,4 solo por ruido
(ver Paso 0).

### Tiempos

| Etapa | Tiempo |
|---|---|
| Línea base: 5 réplicas completas nuevas + 12 rápidas | ~23 + ~15 min |
| Registro + ajuste | 4,7 min |
| Validación (16 moscas, modo completo) | 62 min |
| Piloto (142 moscas, modo rápido) | 2,6 h |
| Análisis | < 1 min |

## Recomendación para el barrido completo

1. **Densificar abajo del 1 %**: 0; 0,05; 0,1; 0,2; 0,5; 1; 2; 5; 10; 20;
   50; 100 %. Ahí ocurre todo el cruce, y el piloto solo lo acota.
2. **Añadir un orden "solo activas"**, o expresar el eje como fracción de las
   1 068 activas o de la actividad total, para separar "cuánto cerebro" de
   "cuánto del cerebro que se usa".
3. **Los 4 órdenes** (más hubs_al_final y por_region) y **3 semillas** de
   orden. Con hubs las semillas solo cambian empates, así que basta 1 de orden
   y 3 de simulación.
4. **Modo completo en la zona del cruce** (≤ 5 %), porque `distancia_max` en
   modo rápido es demasiado ruidosa para el umbral 1,0. El resto, en modo rápido.
5. **`distancia_ref` como métrica principal**, reportando también
   `distancia_z`, la máxima por prueba y Pearson.

Costo aproximado: 4 niveles × 4 órdenes × 3 semillas × 11 fracciones ≈ 530
moscas rápidas (≈ 9,7 h), más ~100 completas en la zona baja (≈ 6,5 h).
Total ≈ 16 h, para correr en 2 noches.

Antes de lanzarlo conviene **mejorar el nivel "tasa"**: es el más prometedor,
pero se desboca en lazos recurrentes. Opciones: ajustar sobre `g(t)`
instantánea (registrar histogramas de entrada, no solo medias), corregir el
sesgo de Jensen, o ponerle a cada neurona un techo igual a su tasa máxima
observada. Es barato probarlo (registro de 5 min + unas pocas moscas al 100 %)
y cambia qué curva vale la pena barrer.

---

# Fase 2b — Arreglar el nivel "tasa" antes del barrido

Métrica principal desde aquí: `distancia_ref` (umbral 1,0); también se reporta
`distancia_z`. Script: `experiments/fase2_tasa.py`. Resultados:
`results/fase2/variantes_tasa.{csv,json}`.

## Diagnóstico

El registro de la mosca con **todo** el interior en "tasa" (modo completo,
misma semilla que el registro original) muestra el problema: las neuronas
activas disparan en promedio **4,4 veces** más que en la original, y su
R² dentro de la red (tasas por condición, frente a la original) tiene una
mediana de 0,14. Es un desbocamiento colectivo. Cada unidad está bien
ajustada (R² del ajuste 0,98), pero el sesgo de Jensen (la ReLU sobre una
entrada que fluctúa da más tasa que la ReLU de la media) se realimenta en los
lazos recurrentes, y al ser Poisson además vuelve la salida muy variable.

## Variantes

Todas usan los mismos g y b (el ajuste es sobre medias, y filtrar no cambia
la media de la entrada).

| Variante | Regla |
|---|---|
| tasa (control) | λ = clip(g·g_syn + b, 0, ∞), con g_syn = `g` (τ = 5 ms) |
| (a) tasa_tope | tope por neurona = su tasa máxima observada (máx. de las 32 medias por condición) |
| (b) tasa_filtrada | entrada `v − v_0`: por la ecuación de Shiu es `g` filtrada otra vez con t_mbr = 20 ms, con ganancia 1. No necesita variables nuevas: en este modo el reset no toca `v` |
| (c) tasa_filtrada_tope | (a) + (b) |

El motor (v6) agrega un parámetro `c_r` (float32) y el modo interno 4. Se
verificó que con todo en modo original el registro sigue siendo **bit a bit
idéntico** al de la Fase 1, y que el control "tasa" reproduce bit a bit las
moscas del piloto (100 % y 2 % de hubs).

## Resultados (mismas semillas para todas: números aleatorios comunes)

(d) se añadió después (ver "Variante (d)" abajo) y usa las mismas semillas.

| | tasa | (a) tope | (b) filtrada | (c) filtrada + tope | (d) regular |
|---|---|---|---|---|---|
| R² del ajuste (mediana, activas) | 0,984 | 0,986 | 0,984 | 0,986 | 0,986 |
| **R² dentro de la red al 100 %** (mediana) | 0,14 | 0,46 | 0,78 | 0,71 | **0,80** |
| tasa media de las activas al 100 % (× original) | 4,35 | 0,95 | 2,26 | 0,97 | **1,01** |
| **CV de los ISI de las activas al 100 %** (mediana; original 0,44) | — | — | — | 0,97 | **0,48** |
| neurona de 58 Hz: distancia_ref / z | 0,92 / 0,88 | 0,94 / 0,90 | 0,96 / 0,91 | 0,96 / 0,92 | 0,92 / 0,90 |
| **100 %: distancia_ref** (2 semillas) | 17,0 | 6,5 | 6,3 | **5,24** (5,32 / 5,16) | 5,50 (5,41 / 5,58) |
| 100 %: distancia_z | 2,55 | 3,07 | 2,14 | 2,48 | 2,87 |
| 100 %: Pearson | 0,69 | 0,91 | 0,94 | 0,94 | **0,96** |
| **100 %: varianza entre ensayos (× original)** | 56 | 3,2 | 16 | 4,0 | **1,9** |
| 2 % hubs primero: distancia_ref | 16,4 | 1,83 | 9,0 | 1,88 | **1,43** |
| 20 % aleatorio: distancia_ref | 3,36 | 3,51 | 2,95 | 3,26 | **2,60** |

Referencias: línea base de pares en modo completo, distancia_ref ≤ 0,97 y
distancia_z ≤ 0,92. Entre réplicas, la razón de varianza va de 0,94 a 1,13.
CV de los ISI en la original: mediana 0,44 (p10–p90: 0,28–0,65; 763 de las
1 068 activas con ≥ 5 spikes en algún ensayo). Se mide como el CV dentro de
cada ensayo de 1 s, promediado sobre los ensayos (registro en modo completo,
misma semilla para todas; `results/fase2/registros/`, no versionado).

## Criterios pedidos

| Criterio | tasa | (a) | (b) | (c) | (d) |
|---|---|---|---|---|---|
| neurona de 58 Hz dentro de la línea base (distancia_ref ≤ 0,97) | ✅ | ✅ | ✅ | ✅ | ✅ |
| R² mediano ≥ 0,95 (ajuste) | ✅ | ✅ | ✅ | ✅ | ✅ |
| varianza al 100 % ≤ 3 × original | ❌ 56× | ❌ 3,2× | ❌ 16× | ❌ 4,0× | ✅ 1,9× |

Notas honestas sobre los criterios:

- **58 Hz:** todas pasan, pero las diferencias entre variantes (0,92–0,96)
  están dentro del ruido de una sola semilla. Es un criterio que no las
  distingue. Contra el rango de las *medianas por réplica* (≤ 0,89), más
  estricto, ninguna pasa, ni el control.
- **R² del ajuste:** todas pasan casi por construcción (el tope solo puede
  quitar error, y las versiones filtradas tienen el mismo ajuste). El R² que
  sí distingue es el R² dentro de la red, y ahí ninguna llega a 0,95.
- **Varianza:** solo (d) baja de 3×. El resto de la varianza extra venía de
  que las unidades eran Poisson (CV ≈ 1), mientras el LIF original es más
  regular (CV ≈ 0,44).

## Variante (d): disparo regular

Pedido: mismo ajuste y tope que (c), pero con disparo regular (integrador
determinista o gamma de orden alto) en lugar de Poisson.

Implementación: un integrador de fase o un contador de eventos gamma
necesita una variable de estado nueva por neurona. En este motor eso es caro,
porque Brian lee todas las variables del umbral de las 127 400 neuronas en
cada paso, y además la ReLU no es compatible con el integrador `linear` del
modelo. En su lugar se usó un **proceso de renovación con tiempo muerto
relativo**, que solo necesita `lastspike` (ya existe por el periodo
refractario):

```
λ = clip(a·(v − v_0)/mV + b, 0, tope)
dispara si  (t − lastspike)·λ > α   y   rand() < λ·dt / (1 − α)
```

Con λ constante, el ISI es α/λ + Exp(media (1 − α)/λ): media exactamente 1/λ
y **CV = 1 − α**. Es como un gamma de orden alto, pero con un CV que se elige
directamente. Se usó un α global de 0,56, para apuntar al CV mediano de la
original (0,44). Resultado: CV medido al 100 % = 0,48. Esa cláusula del umbral
va en un binario aparte (`regular=True`), porque mencionar `lastspike` y `t`
haría más lentas todas las demás corridas.

Verificaciones: con el motor v7 (y con el binario sin la cláusula regular),
la mosca original y la variante (c) dan resultados bit a bit idénticos a los
del motor v6.

## Decisión

Regla fijada de antemano: usar (d) si baja la varianza al 100 % a ≤ 3× **sin
empeorar** distancia_ref al 100 % ni el 2 % de hubs; si no, usar (c).

- Varianza: 1,9× ✅
- 2 % de hubs: 1,43 frente a 1,88 ✅ (mejora)
- distancia_ref al 100 %: 5,50 frente a 5,24 ❌. Empeora ~5 %, y las dos
  semillas de (d) (5,41 y 5,58) quedan por encima de las dos de (c) (5,32 y
  5,16): no es ruido.

**Nivel de tasa del barrido: (c) `tasa_filtrada_tope`.** (d) `tasa_regular`
queda como nivel extra, solo en orden aleatorio y con 1 semilla
(`results/fase2/decision_tasa.json`). Ojo: (d) es mejor que (c) en casi todo
lo demás (R² en la red, tasa media, Pearson, varianza, hubs, 20 % aleatorio).
La regla la descarta solo por el punto de 100 %. Si se quiere cambiar, basta
con editar `decision_tasa.json`: el barrido corre primero los niveles fijos,
así que el cambio no desperdicia simulaciones ya hechas.

## Resultado en sí mismo: "copia local perfecta, red distinta"

Cada neurona de reemplazo, mirada aislada, es una copia casi perfecta de la
original: el ajuste estático explica el 98–99 % de la variación de su tasa
entre condiciones (R² mediano 0,984–0,986), y reemplazar *una sola*
neurona, incluso la más activa, deja a la mosca dentro de la línea base. Sin
embargo, cuando **todas** las neuronas activas se reemplazan a la vez, el R²
de cada neurona *dentro de la red* (sus tasas por condición frente a las de
la original) cae a 0,14 con el modelo ingenuo y no pasa de 0,80 con el mejor.
La mosca resultante está a 5–17 desviaciones típicas de la original.

La brecha entre "cada pieza es fiel" y "el conjunto es fiel" no la cierra un
mejor ajuste por neurona, porque el ajuste ya es casi perfecto. Viene de lo
que el ajuste por medias no captura: las fluctuaciones de la entrada (sesgo de
Jensen), la regularidad del disparo (CV 1 frente a 0,44) y, sobre todo, que
los pequeños errores de cada pieza **se realimentan** en los lazos
recurrentes. Cada mejora local que redujo esa realimentación (tope, filtro,
disparo regular) subió el R² en la red de 0,14 a 0,80, sin cambiar el R²
aislado. Para el barco de Teseo, esto dice que la identidad no se conserva
pieza a pieza: una tabla puede ser idéntica a la que reemplaza y el barco
igual navegar distinto, porque lo que importa es cómo las piezas se corrigen
o se amplifican entre sí.

Tiempos: comparación de (a)–(c) 33 min; CV de la original 5 min; (c) con CV
y (d) 22 min; más ~25 min de una corrida que falló por las referencias
perdidas (ya corregido en el motor).

---

# Fase 2c — Barrido completo

Script: `experiments/fase2_barrido.py` (reanudable). Resultados en
`results/fase2/barrido/`.

| | |
|---|---|
| Eje principal | fracción de las **1 068 neuronas activas** reemplazadas; las inactivas quedan originales |
| Fracciones | 0,2 · 0,5 · 1 · 2 · 5 · 10 · 20 · 35 · 50 · 75 · 100 % (2 a 1 068 neuronas) |
| Órdenes | aleatorio, hubs primero, hubs al final, por región (`super_class`), restringidos a las activas |
| Semillas | 0, 1, 2 (orden y simulación; semillas de simulación distintas de las del piloto) |
| Niveles | binaria, congelada, silenciada y (c) `tasa_filtrada_tope`; extra: (d) `tasa_regular`, aleatorio, semilla 0 |
| Modo | rápido para todo; verificación en modo completo en orden aleatorio, semilla 0, fracciones ≤ 5 %, niveles principales |
| Moscas | 503 rápidas + 20 completas (el 100 % es la misma mosca para todos los órdenes y se corre una vez por semilla) |
| Excluidas siempre | neuronas de estímulo (206) y salidas medidas (1 173), como en el piloto |

**Estimación** (medida antes de arrancar, `barrido/estimacion.json`): 86 s por
mosca rápida y 297 s por mosca completa, ~**13,5 h**. La máquina está más lenta
que en el piloto (65 s por mosca). Unos 10 s se deben al parámetro de tope,
que Brian lee en cada paso, y el resto al estado actual de WSL.

Corrida: 523 de 523 moscas, sin errores. Claude Code cortó el primer
lanzamiento a las 33 moscas por falta de memoria en Windows (no por el
barrido). Se relanzó a mano en una terminal de WSL y retomó donde iba;
terminó el 28-nov-2026 a las 03:55. Moscas rápidas: ~77 s cada una, menos que
lo estimado.

Figuras: `results/fase2/barrido/distancia_ref_vs_activas.png`,
`distancia_z_vs_activas.png` y `pruebas_vs_activas.png`. Datos:
`barrido.csv` (una fila por mosca), `puntos_teseo.csv` (cruces por nivel,
orden, semilla y modo) y `resumen.json`.

## Resultados

### distancia_ref (mediana de 3 semillas, modo rápido)

| nivel · orden | 0,5 % | 1 % | 2 % | 5 % | 10 % | 20 % | 35 % | 50 % | 100 % |
|---|---|---|---|---|---|---|---|---|---|
| (c) tasa · aleatorio | 0,9 | 1,0 | 1,1 | 1,3 | 1,8 | 3,1 | 3,3 | 3,5 | 5,1 |
| (c) tasa · hubs primero | 0,9 | 0,9 | 0,9 | 1,1 | 1,9 | 2,1 | 3,6 | 3,5 | 5,1 |
| (c) tasa · hubs al final | 0,9 | 0,9 | 0,9 | 1,0 | 1,2 | 1,3 | 3,4 | 3,5 | 5,1 |
| (c) tasa · por región | 0,9 | 0,9 | 0,9 | 1,5 | 1,7 | 3,0 | 3,3 | 3,3 | 5,1 |
| binaria · aleatorio | 0,9 | 1,0 | 1,8 | 1,8 | 2,4 | 3,2 | 4,1 | 4,5 | 5,1 |
| congelada · aleatorio | 0,9 | 1,1 | 3,1 | 3,7 | 6,5 | 9,6 | 12,6 | 11,9 | 14,0 |
| silenciada · aleatorio | 0,9 | 1,4 | 3,1 | 3,0 | 5,2 | 8,9 | 11,6 | 12,2 | 17,9 |
| (d) regular · aleatorio (1 semilla) | 0,85 | 1,2 | 1,2 | 2,4 | 2,6 | 2,6 | 2,9 | 3,3 | 5,3 |

Línea base: 0,86 (mediana en modo rápido con 0 % reemplazado). Los demás
órdenes de binaria, congelada y silenciada están en `barrido.csv` y en la
figura.

### Punto de Teseo (primer cruce de distancia_ref = 1)

Mediana de las 3 semillas, en número de neuronas activas reemplazadas (de
1 068). Los cruces se interpolan en escala logarítmica entre las fracciones
medidas (por ejemplo, entre 5 y 11 neuronas), así que son aproximados.

| | aleatorio | hubs primero | hubs al final | por región |
|---|---|---|---|---|
| (c) tasa_filtrada_tope | 15 | 32 | 44 | 24 |
| binaria | 11 | 8 | 28 | 24 |
| congelada | 7 | 7 | 25 | 22 |
| silenciada | 6 | 7 | 23 | 18 |
| (d) tasa_regular (1 semilla) | 7 | — | — | — |

**El resultado principal: la mosca deja de ser "la misma" con entre 6 y 44
neuronas reemplazadas, es decir, entre el 0,6 % y el 4 % de las activas (y
menos del 0,04 % del cerebro).** Ningún nivel ni orden llega al 5 % dentro de
la línea base. El reemplazo más fiel, (c), solo retrasa el cruce entre 1,5 y
4 veces respecto a quitar la neurona.

### ¿Abrupto o gradual?

- **Mosca a mosca, abrupto.** En el orden aleatorio, las semillas difieren
  enormemente entre el 1 % y el 5 %. Por ejemplo, con (c) la semilla 0 cruza
  en ~8 neuronas, la 2 en ~15 y la 1 en ~28. En la semilla 0 la distancia
  salta entre 5 y 11 neuronas (binaria 0,87 → 2,2; silenciada 0,90 → 5,5),
  mientras que en las semillas 1 y 2 sigue cerca de 1. El salto lo causa la
  entrada de neuronas concretas, no la cantidad. En la semilla 0, las
  neuronas 6 a 11 del orden incluyen dos activas de 14–18 Hz (índices 124140
  y 122180); no se aisló cuál es la crítica.
- **En promedio, gradual.** Pasado el cruce, la mediana crece de forma
  aproximadamente lineal en escala logarítmica, sin meseta: más reemplazo,
  más distancia, hasta el 100 %.
- **No monótono con hubs primero.** Con congelada y silenciada la distancia
  llega a un pico al 35–50 % (27 con silenciada) y *baja* al 100 % (18).
  Reemplazar más neuronas puede devolver parte del equilibrio entre
  excitación e inhibición que se había roto.

### Qué orden importa

- **Hubs al final es el más benigno:** con (c), las 214 activas menos
  conectadas (20 %) dejan la distancia en 1,3, y el gran salto llega al 35 %.
  Las neuronas activas pero poco conectadas se pueden reemplazar con poco
  costo.
- **Por región:** las primeras 19 son visuales (óptica, proyección y
  centrífuga visual), y no rompen nada porque la batería no tiene pruebas
  visuales. El cruce llega en cuanto entran las sensoriales y ascendentes
  (posiciones 20–51).
- **Hubs primero:** para los niveles crudos es casi tan malo como el
  aleatorio (7–8 neuronas). Para (c) es tolerable hasta ~30, porque los hubs
  más conectados casi no disparan (las 6 primeras tienen 0–10 Hz) y la tasa
  los copia bien.

### Qué circuito se rompe primero

Primera prueba con z > 1, contando todas las moscas de cada orden (niveles y
semillas): **agua** 26 veces, azúcar 10, jo_todas 7, jo_ce 4 y amargo 2.

- **Agua** es la más frágil en general, y con (c) es la que más se separa en
  los órdenes aleatorio y por región.
- **Con hubs primero se rompe antes la audición (JO).** jo_todas, y luego
  jo_ce, se disparan desde el 1–5 %, mientras el gusto aguanta hasta el 20 %.
  Los hubs más conectados están en la vía auditiva y mecanosensorial.
- **Por región**, jo_ce se rompe al entrar las neuronas sensoriales.

Advertencia: con un umbral de z > 1 por prueba en modo rápido, la "primera
rota" es ruidosa. Sirve como tendencia, no mosca a mosca.

### Niveles al 100 %

| | distancia_ref | distancia_z | Pearson |
|---|---|---|---|
| (c) tasa_filtrada_tope | 5,1 | 2,4 | 0,94 |
| (d) tasa_regular | 5,3 | 2,9 | 0,96 |
| binaria | 5,1 | 4,0 | 0,86 |
| congelada | 14,0 | 7,8 | 0,64 |
| silenciada | 17,9 | 17,9 | 0,42 |

Con distancia_ref, (c) y binaria empatan al 100 %. Con distancia_z y con
Pearson, (c) es claramente mejor: binaria es más ruidosa entre ensayos, y la
métrica normalizada se lo perdona menos que a (c). Entre el 5 % y el 50 %,
(c) queda por debajo de binaria en todos los órdenes.

**(d) frente a (c) (orden aleatorio, extra):** con la misma semilla, (d)
cruza prácticamente igual que (c) (7,3 frente a 7,9 neuronas). Queda por
encima de (c) entre el 1 % y el 10 %, y luego por *debajo* entre el 20 % y el
75 % (2,6–3,9 frente a 3,1–4,5, medianas de (c)). Al 100 % las dos quedan en
~5. Con una sola semilla no se puede separar del ruido de orden.

### Verificación en modo completo (aleatorio, semilla 0, ≤ 5 %)

El cruce coincide con el del modo rápido: 4–6 neuronas en completo frente a
5–8 en rápido, para los cuatro niveles. Pero **las distancias por encima del
umbral son ~1,5–2,5 veces mayores en modo completo** (por ejemplo, silenciada
al 1 %: 11,2 frente a 5,5). Con más ensayos, la varianza de referencia se
estima mejor y las diferencias resaltan más. Por eso el modo rápido sirve
para localizar el punto de Teseo, pero subestima *cuánto* se aleja la mosca
después.

## Conclusión de la Fase 2

El barco de Teseo de esta mosca se hunde muy pronto: reemplazar entre el
0,6 % y el 4 % de las neuronas activas, aun con la mejor copia local
disponible, basta para salir de la variabilidad normal de la mosca original.
El cuánto depende mucho del cuál: unas pocas neuronas concretas (en la vía
sensorial, auditiva o del agua) cargan con casi toda la identidad, mientras
que cientos de neuronas activas pero poco conectadas toleran el reemplazo.
Junto con "copia local perfecta, red distinta", esto sugiere que la identidad
conductual no está repartida de forma pareja: está concentrada en unos pocos
nodos y en cómo sus errores se propagan.

Pendiente posible: aislar las neuronas críticas (reemplazo de una en una de
las neuronas 6–11 de la semilla 0, en modo completo; ~30 min).

---

# Fase 2d — La neurona crítica

Script: `experiments/fase2_critica.py`. Resultados en `results/fase2/critica/`
(`pasos.csv`, `solas.csv`, `sin_critica.csv`, `perfiles.csv` y
`resumen.json`). Todo en modo completo, con el mismo motor de CPU (Brian2
cpp_standalone) y las mismas semillas de simulación que el barrido, con el
nivel (c) `tasa_filtrada_tope` y el orden aleatorio. Fueron 30 moscas nuevas
en ~2,1 h.

## Diseño

1. **Horquilla:** primer par de prefijos del orden (a, b] con
   distancia_ref(a) ≤ 1 < distancia_ref(b). En la semilla 0 es (5, 11], ya
   medido en el barrido. En la semilla 2 se midió en modo completo y salió
   (11, 21].
2. **De una en una:** las a+1, …, b−1 primeras del orden reemplazadas.
3. **Cada sospechosa sola**, sin las demás. En la semilla 0 se probaron las 6
   de la horquilla; en la semilla 2, las que dieron un salto ≥ 0,15 o
   disparan a ≥ 10 Hz.
4. **Quitar la crítica:** las b primeras reemplazadas, menos la del mayor
   salto.

## Resultados

distancia_ref (línea base de pares en modo completo: ≤ 0,97):

| semilla 0 | k = 5 | 6 | 7 | 8 | 9 | 10 | **11** |
|---|---|---|---|---|---|---|---|
| prefijo de k | 0,88 | 0,86 | 0,89 | 0,88 | 0,90 | 0,88 | **1,48** |
| neurona k sola | | 0,85 | 0,86 | 0,84 | 0,87 | 0,85 | **1,39** |

Las 11 primeras sin la neurona 11: **0,88**.

| semilla 2 | k = 11 | 12 | 13 | 14 | 15 | 16 | **17** | 18 | 19 | 20 | 21 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prefijo de k | 0,91 | 0,94 | 0,96 | 0,98 | 0,93 | 0,94 | **1,50** | 1,44 | 1,39 | 1,57 | 1,44 |
| neurona k sola | | 0,88 | | | | 0,89 | **1,49** | | | 0,88 | |

Las 21 primeras sin la neurona 17: **1,00**, en el borde. Queda un efecto
residual pequeño de la neurona 20 (+0,18 en el prefijo, sobre todo en agua),
que sola no hace nada.

**En cada semilla hay una sola neurona que, por sí sola, saca a la mosca de
la línea base.** Su efecto es todo el salto: sola da casi la misma distancia
que el prefijo completo, y sin ella el prefijo vuelve a la línea base. Las
demás de la horquilla, sumadas, no hacen nada. **Es una neurona distinta en
cada semilla**, pero las dos tienen el mismo papel.

## Las dos neuronas críticas

| | semilla 0 | semilla 2 |
|---|---|---|
| índice / FlyWire ID | 122180 / 720575940643867296 | 4346 / 720575940607272649 |
| tipo celular | CB4058 | CB0553 |
| clase / flujo | central, intrínseca | central, intrínseca |
| lado | centro | derecho |
| hemilinaje | primario putativo | primario putativo |
| neurotransmisor | GABA (inhibidora) | acetilcolina (excitadora) |
| tasa media / máxima | 14,5 / 66 Hz | 12,3 / 69 Hz |
| tasa en azúcar / amargo / agua / JO | 32,7 / 33,0 / 0,8 / 0 Hz | 32,2 / 20,3 / 4,1 / 0 Hz |
| R² del ajuste ReLU con tope | 0,986 | 0,998 |
| presinápticas (sinapsis) | 304 (7 425) | 260 (3 895) |
| postsinápticas (sinapsis) | 298 (5 944) | 270 (3 995) |
| sinapsis sobre MN9 / MN9 contralateral | 10 / 15 (inhibidoras) | 3 / **472** (excitadoras) |
| saltos desde el estímulo de azúcar → hasta MN9 | 2 → 1 | 2 → 1 |
| entradas principales | CB0771, CB0910, CB0724 | CB0824, DNge146, CB0856 |
| salidas principales | CB0700, CB0910 | MN9 contralateral (472), CB0493, CB0855 |
| **prueba que rompe** (z sola) | **azúcar 1,43 y amargo 1,37**; agua 0,91; JO ~0,84 | **azúcar 1,61, agua 1,51, amargo 1,37**; JO ~0,81 |

Las dos son **presinápticas directas de MN9**, la lectura de las tres
pruebas de gusto, y disparan fuerte en esas pruebas. Ninguna toca la
audición (JO): las pruebas jo_ce y jo_todas quedan en la línea base.

**Disparar rápido no basta.** Otras sospechosas de 14–18 Hz no hacen nada
solas. Son AMMC028 (124140, 17,6 Hz), SAD077 (51457, 14,2 Hz) y CB3320
(76575, 14,8 Hz), todas de la vía auditiva y a uno o dos saltos de sus
lecturas. Ser una buena copia tampoco basta: las dos críticas tienen un
ajuste casi perfecto (R² 0,986 y 0,998). Es otra vez "copia local perfecta,
red distinta", ahora con una sola neurona.

## Una regla que predice el punto de Teseo

De las 1 068 activas reemplazables, **49 son presinápticas directas de MN9 y
disparan a más de 5 Hz en las pruebas de gusto**. La primera de esas 49 en
cada orden aleatorio cae en la posición:

| semilla | primera presináptica de MN9 activa | cruce medido |
|---|---|---|
| 0 | 11 (CB4058) | entre 5 y 11, crítica = 11 ✅ |
| 1 | 25 | entre 21 y 53 (modo rápido, ~28) ✅ |
| 2 | 17 (CB0553) | entre 11 y 21, crítica = 17 ✅ |

La regla predice el cruce en las tres semillas. La de la semilla 1 es una
predicción no verificada neurona a neurona. Con 49 de 1 068 (4,6 %), lo
esperable al azar es tocar la primera hacia la posición ~22. Eso explica que
el punto de Teseo del orden aleatorio caiga entre 6 y 44 neuronas y varíe
tanto entre semillas.

**Matiz importante:** "crítica" es relativo a la batería. Tres de sus cinco
pruebas leen MN9, así que las neuronas cercanas a MN9 pesan mucho en la
distancia. Con una batería con más pruebas visuales o motoras, las críticas
serían otras. No se probó si *todas* las 49 rompen solas; solo dos, y las dos
lo hacen.

## Interpretación

El quiebre no es una acumulación de pequeños errores: es una sola pieza. La
identidad de esta mosca, medida con esta batería, depende de un puñado de
neuronas que hablan directamente con la neurona de salida. Si se reemplaza
una de ellas, aun con una copia que explica el 99 % de su tasa, el error que
queda llega a MN9 sin que nada lo amortigüe. Las neuronas más lejanas de la
salida pueden equivocarse más sin que se note.
