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
ajustada (R² del ajuste 0,98); la explicación probable, no probada, es que el sesgo de Jensen (la ReLU sobre una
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

## Observación: "copia local buena, red peor"

> **Corrección posterior:** esta sección presentaba la idea como resultado y
> daba la realimentación como causa. Es una observación; el mecanismo es una
> hipótesis no probada. Ver la sección "Figura: R² aislado frente a R²
> dentro de la red", que agrega el techo de ruido, y "La copia aislada de
> verdad", que mide la copia funcionando sola (R² 0,90, no 0,99): la copia
> local es buena, no perfecta.

El ajuste de cada neurona de reemplazo, mirado aislado, es casi perfecto: el ajuste estático explica el 98–99 % de la variación de su tasa
entre condiciones (R² mediano 0,984–0,986), y reemplazar *una sola*
neurona, incluso la más activa, deja a la mosca dentro de la línea base. Sin
embargo, cuando **todas** las neuronas activas se reemplazan a la vez, el R²
de cada neurona *dentro de la red* (sus tasas por condición frente a las de
la original) cae a 0,14 con el modelo ingenuo y no pasa de 0,80 con el mejor.
La mosca resultante está a 5–17 desviaciones típicas de la original.

La brecha entre "cada pieza es fiel" y "el conjunto es fiel" no la cierra un
mejor ajuste por neurona, porque el ajuste ya es casi perfecto. Candidatos
para explicarla, sin separar entre ellos: lo que el ajuste por medias no
captura (las fluctuaciones de la entrada, o sesgo de Jensen; la regularidad
del disparo, CV 1 frente a 0,44) y que los pequeños errores de cada pieza
podrían **realimentarse** en los lazos recurrentes. Cada mejora local (tope,
filtro, disparo regular) subió el R² en la red de 0,14 a 0,80 sin cambiar el
R² aislado, lo que es compatible con la realimentación pero no la demuestra.
La metáfora del barco (una tabla idéntica a la que reemplaza y el barco
navegando distinto) describe lo observado, no por qué ocurre.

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
Esto sugiere que la identidad conductual, medida con esta batería, no está
repartida de forma pareja: está concentrada en unos pocos nodos. Que el daño
llegue por cómo se propagan sus errores es una hipótesis, no un resultado.

Pendiente posible: aislar las neuronas críticas (reemplazo de una en una de
las neuronas 6–11 de la semilla 0, en modo completo; ~30 min).

---

# Fase 2d — La neurona crítica

Script: `experiments/fase2_critica.py`. Resultados en `results/fase2/critica/`
(`pasos.csv`, `solas.csv`, `sin_critica.csv`, `perfiles.csv` y
`resumen.json`). Todo en modo completo, con el mismo motor de CPU (Brian2
cpp_standalone) y las mismas semillas de simulación que el barrido, con el
nivel (c) `tasa_filtrada_tope` y el orden aleatorio. Fueron 29 moscas nuevas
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
ajuste casi perfecto (R² 0,986 y 0,998): una copia aislada fiel no
garantiza que la mosca no cambie, ni siquiera con una sola neurona.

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

---

# Fase 2d, parte 2 — Las 49 presinápticas de MN9, una por una

Script: `experiments/fase2_mn9.py`. Resultados en `results/fase2/critica/`
(`presinapticas_mn9.csv` con una fila por neurona y todos sus rasgos,
`rasgos_rompen.csv` y `resumen_mn9.json`).

**Diseño:**
- Se reemplazaron, cada una sola, las 49 neuronas activas y reemplazables que
  hacen sinapsis directa sobre MN9 o sobre MN9 contralateral y disparan a
  más de 5 Hz en las pruebas de gusto.
- Nivel (c), modo completo, mismo motor de CPU que el barrido y la misma
  semilla de simulación para todas: la de la semilla 0 del barrido.
- Fueron 53 moscas completas y 22 rápidas, en 4,5 h en la sesión tmux `mn9`.
- "Rompe" significa distancia_ref > 1; las pruebas rotas son las de z > 1.

## Resultado: rompen 15 de 49

17 quedan fuera de la línea base de pares (> 0,97).

| neurona | tipo | NT | sinapsis sobre MN9 (ipsi / contra) | Hz en gusto | distancia_ref | pruebas rotas |
|---|---|---|---|---|---|---|
| 21319 | sin anotar | inhibidora | 1 / 8 | 54 | **4,35** | azúcar, amargo, agua |
| 99364 | CB0393 | ACh | 0 / 2 | 27 | **3,59** | las cinco (también JO) |
| 56488 | CB0553 izq. | ACh | 424 / 1 | 23 | 1,56 | azúcar, amargo, agua |
| 4346 | CB0553 der. | ACh | 3 / 472 | 20 | 1,44 | azúcar, amargo, agua |
| 100552 | CB0051 | ACh | 1 / 3 | 13 | 1,40 | azúcar, agua |
| 122180 | CB4058 | GABA | 10 / 15 | 23 | 1,39 | azúcar, amargo |
| 35807 | CB0824 der. | ACh | 20 / 0 | 8 | 1,36 | azúcar, amargo, agua |
| 60755 | CB0824 izq. | ACh | 0 / 7 | 8 | 1,27 | azúcar, amargo |
| 110371 | CB0419 | GABA | 4 / 0 | 37 | 1,23 | azúcar, amargo, agua |
| 46467 | CB0493 der. | ACh | 11 / 321 | 12 | 1,19 | azúcar, amargo, agua, jo_ce |
| 100113 | CB0493 izq. | ACh | 281 / 10 | 18 | 1,13 | azúcar, jo_ce |
| 109376 | CB0855 izq. | ACh | 0 / 7 | 13 | 1,11 | azúcar, amargo |
| 99123 | CB0038 | ACh | 0 / 2 | 21 | 1,08 | azúcar, amargo, agua |
| 94000 | CB0855 der. | ACh | 4 / 0 | 14 | 1,06 | azúcar, amargo, agua |
| 72797 | CB0896 izq. | glutamato | 0 / 3 | 8 | 1,03 | azúcar, amargo |

Las 34 restantes quedan entre 0,82 y 0,97. Entre ellas hay neuronas con
muchísimas sinapsis sobre MN9, como 38695 (570 sinapsis, 0,93), 111878 (457,
0,83) y 65170 (CB0465, 393, 0,88), y neuronas muy rápidas, como 103737
(CB0118, GABA, 41 Hz, 0,88). La tabla completa está en
`presinapticas_mn9.csv`.

## ¿Qué distingue a las que rompen?

**1. El tipo celular, mejor que cualquier rasgo numérico.** Las parejas
izquierda/derecha del mismo tipo coinciden casi siempre:

| tipo | izquierda | derecha | |
|---|---|---|---|
| CB0553 (ACh) | 1,56 | 1,44 | rompen las dos |
| CB0824 (ACh) | 1,27 | 1,36 | rompen las dos |
| CB0855 (ACh) | 1,11 | 1,06 | rompen las dos |
| CB0493 (ACh) | 1,13 | 1,19 | rompen las dos |
| CB0896 (glutamato) | 1,03 | 0,93 | en el borde |
| CB0573 (dopamina) | 0,89 | 0,88 | no rompe ninguna |
| CB0055 (GABA) | 0,86 | 0,87 | no rompe ninguna |
| CB0465 (GABA) | 0,88 | 0,83 | no rompe ninguna |
| CB0473 (ACh) | 0,85 | 0,89 | no rompe ninguna |

Coinciden 8 de 9 parejas, y la que no coincide está en el umbral. El efecto
de reemplazar una neurona es una propiedad de su tipo celular, no un
accidente de esa neurona concreta. Que las dos copias se comporten igual es
además una prueba de reproducibilidad: son simulaciones distintas, cada una
con su propia neurona.

**2. El signo, como tendencia.**

| neurotransmisor | rompen / total |
|---|---|
| acetilcolina (excitadora) | **11 / 19** (58 %) |
| GABA (inhibidora) | 2 / 15 (13 %) |
| glutamato (inhibidor en este modelo) | 1 / 6 |
| dopamina | 0 / 2 |
| sin anotar | 1 / 7 |

La mejor regla de un solo rasgo es "sinapsis sobre MN9 con signo ≥ 2", es
decir, excitadora con al menos 2 sinapsis sobre MN9. Acierta en el 78 % de
los casos (`rasgos_rompen.csv`). Pero las dos que más rompen contradicen el
signo: la 21319, inhibidora, es la peor de todas, y la CB0393 es excitadora
con solo 2 sinapsis.

**3. Las sinapsis sobre MN9 importan poco.** La correlación de rangos con la
distancia es 0,27. Las tres neuronas con más de 400 sinapsis sobre MN9 se
reparten así: una rompe (CB0553 izquierda, 1,56) y dos no (0,93 y 0,83). Las
dos que más rompen tienen menos de 10. Tampoco importa la tasa sola
(correlación de 0,12) ni el R² del ajuste: todas están entre 0,87 y 1,00.

**4. Lo que más correlaciona es la salida total de la neurona** (sinapsis de
salida a todo el cerebro), con una correlación de rangos de 0,50. Eso sugiere
que el daño no llega solo por la sinapsis directa sobre MN9, sino por toda la
red que la neurona alimenta. La CB0393, por ejemplo, rompe también las dos
pruebas de JO, que no leen MN9.

**Conclusión:** ser presináptica de MN9 es casi una condición necesaria para
el quiebre temprano en gusto, pero no suficiente: solo rompen 15 de 49.
Quiénes rompen lo decide el tipo celular. Las excitadoras de los tipos
CB0553, CB0824, CB0855 y CB0493 rompen siempre; las inhibidoras de
CB0055, CB0465 o CB0573 casi nunca. Ningún rasgo simple (sinapsis, tasa,
signo) lo predice bien por sí solo.

## Verificación de la semilla 1

Predicción: la crítica es la presináptica de la posición 25, la 60755
(CB0824 izquierda, ACh, 7 sinapsis sobre MN9 contralateral, 8 Hz en gusto).

| | distancia_ref | z azúcar | z amargo | z agua | z jo_ce | z jo_todas |
|---|---|---|---|---|---|---|
| 21 primeras | 1,03 | 0,94 | 0,93 | 0,85 | 1,03 | 0,89 |
| 24 primeras | 1,05 | 0,84 | 0,92 | 1,08 | 0,97 | 0,92 |
| **25 primeras** | **1,31** | **1,41** | **1,30** | 0,92 | 1,05 | 0,90 |
| 41 primeras | 1,88 | 1,54 | 1,52 | 1,41 | 1,44 | 1,60 |
| 41 primeras sin la 25 | 1,67 | 0,99 | 1,16 | 1,40 | 1,47 | 1,57 |
| la 25 sola | 1,35 | 1,49 | 1,68 | 1,00 | 0,94 | 0,81 |

**Confirmada en lo esencial, con un matiz:**

- La 60755 produce el mayor salto (1,05 → 1,31), rompe sola (1,35) y rompe
  exactamente las pruebas de gusto. Sin ella, azúcar vuelve a la línea base
  (1,54 → 0,99) y amargo baja de 1,52 a 1,16. Es la crítica del gusto en la
  semilla 1, y es del tipo CB0824, que también rompe en su versión derecha.
- Pero en modo completo la semilla 1 ya está apenas sobre el umbral con 21
  neuronas (1,03; sin ninguna prueba claramente rota). En las semillas 0 y 2
  no pasaba esto.
- Entre la 26 y la 41, otras neuronas rompen las pruebas de JO (z ≈ 1,5),
  que no dependen de MN9. Por eso, al quitar la 25 de las 41, el gusto se
  arregla pero la distancia total no vuelve a la línea base. En esta semilla,
  JO tiene su propia neurona crítica cerca, fuera del conjunto de MN9.

## (d) con 3 semillas (orden aleatorio, modo rápido)

Mediana de distancia_ref de las 3 semillas:

| | 1 % | 2 % | 5 % | 10 % | 20 % | 35 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|---|---|---|---|
| (c) tasa_filtrada_tope | 0,95 | 1,10 | 1,29 | 1,84 | 3,09 | 3,28 | 3,50 | 4,45 | **5,07** |
| (d) tasa_regular | 0,92 | **0,96** | **1,10** | **1,46** | **2,27** | **2,92** | **3,31** | **3,93** | 5,37 |

Punto de Teseo (número de neuronas):

| semilla | 0 | 1 | 2 | mediana |
|---|---|---|---|---|
| (c) | 7,9 | 27,8 | 15,4 | 15 |
| (d) | 7,3 | 34,8 | 35,5 | **35** |

Con 3 semillas se confirma lo que insinuaba la Fase 2b. **(d) es mejor que
(c) en todo el régimen intermedio**: retrasa el cruce de 15 a 35 neuronas
(mediana) y queda por debajo entre el 2 % y el 75 %, en las tres semillas a
partir del 5 %. Solo pierde al 100 % (5,4 frente a 5,1). La regla de decisión
fijada antes del barrido, que miraba solo el 100 % y el 2 % de hubs, eligió
(c). Visto el barrido, la elección habría sido (d) si la regla hubiera mirado
el punto de Teseo. Se deja la decisión como estaba, pero queda anotado. En la
semilla 0 las dos cruzan igual porque la neurona crítica (CB4058) es la misma.
Las figuras del barrido se regeneraron con (d) en 3 semillas.

---

# Figura: R² aislado frente a R² dentro de la red

Figura: `results/fase2/r2_aislado_vs_red.png`. Datos por neurona:
`results/fase2/r2_aislado_vs_red.csv`. Script: `experiments/fase2_r2_figura.py`.
Solo usa datos ya guardados; no se corrió ninguna simulación.

**Qué se compara.** Hay un punto por cada una de las 1 068 neuronas activas.

- **Eje x, error aislado** (1 − R²): el R² del ajuste estático (ReLU con tope)
  de la tasa de la neurona frente a su entrada, en la mosca original. Mide qué
  tan bien la copia reproduce a la neurona si recibe exactamente la entrada
  que recibía en la red intacta.
- **Eje y, error en la red** (1 − R²): sus tasas en las 32 condiciones con el
  100 % de las neuronas reemplazadas, frente a las de la original. Sale del
  mismo registro en modo completo que se usó en la Fase 2b.

Los dos ejes son logarítmicos para separar la zona de copias casi perfectas.
Sobre la diagonal, la neurona es peor en la red que aislada. Hay un panel para
(c) y otro para (d). Se marcan:

- las 49 presinápticas de MN9 (en azul las 34 que no rompen solas, en naranja
  las 15 que sí);
- las críticas de las semillas 0, 1 y 2 (CB4058, CB0824 y CB0553).

## Qué muestra

| | (c) | (d) |
|---|---|---|
| R² mediano aislado | 0,99 | 0,99 |
| R² mediano en la red (100 %) | 0,71 | 0,80 |
| neuronas peores en la red que aisladas | 95 % | 96 % |
| neuronas con R² en la red < 0 | 199 | 238 |

1. **Casi todas quedan sobre la diagonal.** Cada neurona sigue peor a su
   original dentro de la red reemplazada que con su entrada original.
2. **La brecha depende mucho de la tasa de disparo, pero no es ruido.** La
   correlación de rangos entre la tasa media y el R² en la red es de 0,81 con
   (c) y 0,82 con (d). El techo de ruido (abajo) es la original corrida con
   otras 2 semillas frente al mismo registro de referencia:

   | tasa media | n | R² aislado | techo de ruido | R² en la red (c) | R² en la red (d) | error de (c) sobre el ruido | neuronas de (c) por encima del ruido |
   |---|---|---|---|---|---|---|---|
   | < 1 Hz | 535 | 0,92 | 0,93 | 0,25 | 0,17 | 91 % | 80 % |
   | 1–5 Hz | 281 | 0,99 | 0,998 | 0,84 | 0,91 | 99 % | 100 % |
   | > 5 Hz | 252 | 0,995 | 1,000 | 0,95 | 0,96 | 99 % | 100 % |
   | todas | 1 068 | 0,99 | 0,995 | 0,71 | 0,80 | 98 % | 90 % |

   "Error sobre el ruido" es 1 − (error mediano del techo / error mediano en
   la red). "Por encima del ruido" cuenta las neuronas cuyo error en la red
   supera el de las dos corridas originales. Con (d) las cifras son casi
   iguales: 98 % del error y 93 % de las neuronas.

   En una versión anterior de esta sección supuse que el R² bajo de las
   neuronas lentas era sobre todo ruido de conteo. **El techo de ruido lo
   descarta:** la original contra sí misma da 0,93 en las neuronas de menos
   de 1 Hz, frente a 0,25 con (c). Así que la caída de 0,99 a 0,71–0,80 de
   la Fase 2b es real, y el 98 % del error queda por encima del ruido. Lo que
   sí depende de la tasa es el tamaño del daño: las neuronas lentas se
   desvían mucho, y las de más de 5 Hz siguen siendo buenas copias aun con
   todo reemplazado (0,95), aunque también por encima del ruido.
3. **Las neuronas críticas no se distinguen en esta figura.** Las 15 que
   rompen solas tienen el mismo R² aislado (0,991) y casi el mismo R² en la
   red (0,83 con (c)) que las 34 que no rompen (0,82). La correlación de
   rangos entre lo que rompe una neurona sola y su R² en la red es de −0,10
   con (c) y −0,17 con (d), es decir, nula. CB4058 es la peor de las tres
   críticas en la red (0,51), pero CB0553 (0,83) y CB0824 (0,83) están en la
   media. **Ser una copia menos fiel no explica por qué una neurona rompe a la
   mosca.**

## Qué no muestra

- **El techo de ruido es solo de la original.** Se corrió después
  (`experiments/fase2_techo_ruido.py`, 2 registros de 5 min,
  `registros/original_s20.npz` y `original_s21.npz`; tercer panel de la
  figura y `results/fase2/r2_por_tasa.csv`). No hay un segundo registro de
  (c) al 100 % con otra semilla, así que no se sabe cuánto varía la mosca
  reemplazada entre semillas. Costaría otros 5 min.
- **No dice nada de las neuronas reemplazadas de a una.** Las críticas se
  probaron solas, pero de esas corridas solo se guardaron las salidas, no la
  tasa de cada neurona. La figura usa el registro al 100 %, otra situación.
  Para el R² en la red de cada presináptica de MN9 reemplazada sola harían
  falta **49 registros en modo completo, ~3,7 h de CPU**.
- **No es causal.** Que una neurona esté peor en la red puede deberse a ella
  o a que le llega otra entrada, porque todas sus presinápticas también están
  reemplazadas. La figura no distingue entre las dos causas.

## Cómo cambia la lectura de "copia local buena, red peor"

"Copia local buena, red peor" (antes "copia local perfecta, red distinta";
"perfecta" exageraba: ver abajo la copia aislada funcionando, con R² 0,90)
es una observación, no una conclusión ni un mecanismo demostrado. Lo que sí
está medido: el ajuste de cada copia es casi perfecto (R² 0,99), la copia
funcionando aislada es buena (0,90), y dentro de la red reemplazada cada neurona se
aleja de su original bastante más de lo que explica el ruido (98 % del error
por encima del techo). La mosca con todo reemplazado queda a 5 desviaciones
típicas de la original.

Lo que no está demostrado:
- **Que el error venga de que la red amplifica errores pequeños.** Es una
  hipótesis compatible con los datos, pero ninguna prueba aquí separa
  amplificación de, por ejemplo, un error sistemático que el ajuste por
  medias no ve.
- **Que la fidelidad por neurona explique el quiebre.** El quiebre temprano
  (Fase 2d) no lo deciden las peores copias, sino unas pocas neuronas
  cercanas a la salida, de ciertos tipos celulares, que son copias tan
  buenas como las demás.
- **El daño se concentra en las neuronas lentas.** Las de más de 5 Hz siguen
  en 0,95 dentro de la red; no está claro si las lentas importan para la
  conducta.

---

# EXPLORATORIO: ¿el sesgo de la copia predice qué presináptica de MN9 rompe?

Script: `experiments/fase2_mn9_sesgo.py`. Datos:
`results/fase2/critica/sesgo_mn9.csv`, `sesgo_mn9_predictores.csv` y
`sesgo_mn9.json`. Solo datos guardados, sin simular.

**Es exploratorio:** son 49 neuronas, se probaron 10 predictores contra uno
de referencia, y no se corrigió por comparaciones múltiples. Nada de esto
debe leerse como confirmado.

**Qué sesgo hay guardado.** El sesgo con signo de la unidad estocástica
funcionando aislada **no está guardado**: para medirlo habría que correr cada
copia sola con la entrada original. Usé dos aproximaciones:
- **sesgo del ajuste:** media sobre las 32 condiciones de (predicción del
  ajuste con la entrada original − tasa original), en Hz. Es el sesgo de la
  función estática, no de la unidad que dispara.
- **sesgo en la red:** media de (tasa con (c) al 100 % − tasa original). Mide
  la neurona dentro de la red reemplazada, no aislada.

El sesgo del ajuste es diminuto: mediana +0,11 Hz (p10–p90 de −0,21 a
+0,27 Hz), un 1,8 % de la tasa en mediana. El sesgo en la red es mayor:
mediana +0,38 Hz (p10–p90 de −0,48 a +1,28 Hz).

**Resultado** (correlación de rangos con la distancia_ref de la neurona
reemplazada sola; IC del 95 % por bootstrap de neuronas, 10 000 remuestreos;
la diferencia es pareada contra la salida total):

| predictor | rho | IC 95 % | diferencia con salida total | IC 95 % de la diferencia |
|---|---|---|---|---|
| salida total (referencia) | 0,50 | 0,24 a 0,70 | — | — |
| \|sesgo en la red\| × peso sobre MN9 | 0,44 | 0,14 a 0,69 | −0,06 | −0,44 a 0,31 |
| sesgo del ajuste × peso sobre MN9 | 0,43 | 0,13 a 0,66 | −0,08 | −0,47 a 0,30 |
| sesgo en la red × peso sobre MN9 | 0,41 | 0,12 a 0,65 | −0,09 | −0,45 a 0,26 |
| \|sesgo del ajuste\| × peso sobre MN9 | 0,40 | 0,10 a 0,65 | −0,10 | −0,49 a 0,28 |
| \|sesgo en la red\| × salida total | 0,29 | −0,01 a 0,56 | −0,21 | −0,52 a 0,11 |
| sesgo en la red × salida total | 0,24 | −0,08 a 0,51 | −0,27 | −0,58 a 0,05 |
| \|sesgo del ajuste\| × salida total | 0,22 | −0,08 a 0,49 | −0,28 | −0,61 a 0,05 |
| sesgo en la red, solo | 0,20 | −0,11 a 0,48 | −0,31 | −0,62 a 0,02 |
| sesgo del ajuste × salida total | 0,19 | −0,12 a 0,48 | −0,31 | −0,66 a 0,05 |
| sesgo del ajuste, solo | 0,07 | −0,23 a 0,37 | −0,43 | −0,80 a −0,03 |

El peso sobre MN9 es con signo: signo del neurotransmisor × sinapsis sobre
MN9 (ipsi + contra).

**Lectura:**
- **Ningún predictor con sesgo supera a la salida total.** Todas las
  diferencias son negativas, aunque sus intervalos son anchos e incluyen el
  cero salvo una (el sesgo del ajuste solo, que es claramente peor).
- **Multiplicar por el sesgo no agrega nada.** Los productos con el peso
  sobre MN9 (rho 0,40–0,44) valen lo mismo que el peso con signo solo
  (rho 0,41). Los productos con la salida total *empeoran* a la salida
  total sola (de 0,50 a 0,19–0,29): el sesgo mete ruido.
- **Con 49 neuronas no se puede distinguir entre predictores** con rho de
  0,4 a 0,5: los intervalos de las diferencias van de −0,45 a +0,30. Para
  separarlos harían falta muchas más neuronas probadas solas.

La pregunta de fondo (¿rompe más la copia que se equivoca más, en la
dirección que importa?) queda sin respuesta, porque el sesgo relevante, el
de la unidad estocástica aislada, no está medido. Medirlo no requiere
simular la mosca entera: basta con correr cada una de las 49 copias sola,
alimentada con la entrada original registrada, lo que sería barato (minutos),
pero exige un script nuevo.

---

# La copia aislada de verdad: entrada original y disparo al azar

Script: `experiments/fase2_copia_aislada.py`. Datos en
`results/fase2/copia_aislada/`: `registro.npz`, `comparacion.csv` (por
neurona), `por_tasa.csv`, `mn9.json`, `mn9_sesgo_aislado.csv`. Figuras:
`descomposicion.png` y el panel superior izquierdo de
`results/fase2/r2_aislado_vs_red.png`.

**Cómo se midió.** A cada una de las 1 068 activas se le agregó una "sombra":
una unidad (c) con sus parámetros ajustados, al final del `NeuronGroup`, que
recibe exactamente las mismas sinapsis de entrada que la neurona (mismos
presinápticos, pesos y retardo) pero no tiene sinapsis de salida. La red es
la mosca original intacta, así que cada sombra ve los mismos spikes de
entrada que su neurona en cada ensayo, dispara con su propio azar y no
realimenta a nadie. Es la batería completa (32 condiciones × 20 ensayos de
1 s) con el motor oficial de CPU: 1 corrida, 5,5 min con 12 procesos, para
las 1 068 a la vez (341 067 sinapsis duplicadas).

Comprobaciones: la parte original de esa corrida se comporta como la
original (R² mediano 0,996 frente a la referencia, igual que el techo de
ruido), y las sombras disparan en total el 96 % que sus neuronas.

## Cuatro R² por grupo de tasa

Todos contra el mismo registro de referencia de la original (medianas):

| tasa | n | ajuste estático | copia aislada con azar | en la red (c) | techo de ruido |
|---|---|---|---|---|---|
| < 1 Hz | 535 | 0,92 | 0,48 | 0,25 | 0,93 |
| 1–5 Hz | 281 | 0,99 | 0,96 | 0,84 | 0,998 |
| > 5 Hz | 252 | 0,995 | 0,98 | 0,95 | 1,000 |
| todas | 1 068 | 0,99 | 0,90 | 0,71 | 0,995 |

La copia funcionando sola es peor que su ajuste, sobre todo en las neuronas
lentas (0,92 → 0,48). Comparada con su propia neurona en la misma corrida
(misma entrada exacta, sin la diferencia de realización del estímulo) da casi
lo mismo: 0,91 de mediana.

## De dónde sale la brecha

Descomposición aditiva del error mediano en la red (1 − R²), con todos los
errores contra la misma referencia:

- **ruido:** el techo de ruido;
- **ajuste:** el error del ajuste estático;
- **copia funcionando:** aislada − ruido − ajuste (lo que agregan el azar del
  disparo y la dinámica que el ajuste sobre medias no ve);
- **residuo en la red:** en la red − aislada.

| tasa | ruido | ajuste | copia funcionando | residuo en la red | 1 − R² en la red |
|---|---|---|---|---|---|
| < 1 Hz | 9 % | 11 % | 49 % | 31 % | 0,75 |
| 1–5 Hz | 1 % | 5 % | 18 % | 76 % | 0,16 |
| > 5 Hz | 1 % | 10 % | 21 % | 68 % | 0,05 |
| todas | 2 % | 5 % | 28 % | 66 % | 0,29 |

**Cómo leer esta tabla, y cómo no:**
- **"Residuo en la red" es un residuo, no un mecanismo.** Es lo que queda
  después de restar lo demás, e incluye el error acumulado: dentro de la red,
  cada copia recibe entradas que ya vienen de otras copias equivocadas. No
  separa amplificación por retroalimentación de simple suma de errores que
  llegan por las entradas, y **no demuestra retroalimentación**.
- **Los porcentajes dependen de cómo se reparte el error.** Son diferencias
  de medianas (no medianas de diferencias), suponen que los errores se suman,
  y el orden de la resta asigna a "copia funcionando" lo que podría ser una
  interacción entre ajuste y azar. Otra forma de repartir daría otros números.
- **Qué sí dice:** en las neuronas lentas (< 1 Hz), la mayor parte del error
  ya está en la copia funcionando sola, antes de la red. En las de más de
  1 Hz, la copia sola es buena (0,96–0,98) y la mayor parte del error aparece
  solo dentro de la red reemplazada.

**Sesgo real de la copia.** Media sobre condiciones de (tasa de la sombra −
tasa de su neurona en la misma corrida): casi nulo en las lentas (+0,002 Hz),
−0,06 Hz (−2 %) en las de 1–5 Hz y −0,48 Hz (−4,6 %) en las de más de 5 Hz.
Las copias rápidas disparan un poco menos que sus neuronas.

## EXPLORATORIO: el sesgo real en las 49 presinápticas de MN9

Una sola comparación, fijada antes de correr: |sesgo real de la copia
aislada| × salida total frente a la salida total sola, como predictores de la
distancia_ref al reemplazar cada neurona sola (correlación de rangos, IC del
95 % por bootstrap de neuronas, 10 000 remuestreos, diferencia pareada).

| predictor | rho | IC 95 % |
|---|---|---|
| salida total | 0,50 | 0,24 a 0,71 |
| \|sesgo real\| × salida total | 0,38 | 0,08 a 0,63 |
| diferencia | −0,13 | −0,43 a 0,18 |

El sesgo real no mejora la predicción; si acaso la empeora, aunque el
intervalo incluye el cero. El sesgo con signo solo da rho −0,14. Sesgo de las
49: mediana −0,21 Hz (p10–p90 de −0,90 a +0,29 Hz). Con esto se cierra la
pregunta del sesgo para estas 49: no es lo que separa a las que rompen.

## Cierre de la Fase 2

- La copia local es **buena, no perfecta**: su ajuste es casi perfecto
  (0,99), pero funcionando sola, con su azar, baja a 0,90 (0,48 en las
  neuronas de menos de 1 Hz).
- Dentro de la red reemplazada cada neurona queda **peor** (0,71), bastante
  por encima del ruido.
- La mayor parte de esa caída adicional en las neuronas de más de 1 Hz
  aparece solo en la red. Es un residuo que incluye error acumulado; que sea
  retroalimentación es una hipótesis sin probar.
- Ni la fidelidad de la copia ni su sesgo explican qué neuronas rompen a la
  mosca solas; lo que más se asocia es la salida total y el tipo celular
  (Fase 2d).
