# Fase 3 — Mapa de la identidad (plan y piloto)

**Pregunta.** ¿Qué neuronas activas rompen a la mosca al reemplazarlas
*solas* con (c)? ¿Cuánto depende eso de la batería (de qué se lee)? ¿Sirve el
mapa para predecir el punto de Teseo?

Este documento se escribió y se subió **antes** de lanzar el piloto. Lo que
sigue es el plan; los resultados del piloto van en su sección, al final.

## Motor y almacenamiento

- **Todo en GPU** (`experiments/gpu/motor_gpu.py`, validado contra CPU; ver
  `notes/gpu.md`), lote de 128. **No se mezclan distancias de CPU y GPU**:
  la referencia, las réplicas, las líneas base y las moscas reemplazadas de
  la Fase 3 salen todas de la GPU. Con CPU solo se comparan *veredictos*.
- Scripts: `experiments/fase3/preparar.py` (venv de CPU: exporta entradas y
  elige el piloto), `correr.py` (venv de GPU: simula) y `analizar.py` (venv
  de CPU: líneas base, umbrales y resultados).
- **Cada mosca guarda los conteos de spikes por ensayo** (32 condiciones ×
  ensayos) de todas las neuronas que disparan en alguna original de GPU, más
  las salidas (`activas_ref.npy`), y el total de spikes fuera de ese
  conjunto. Así se puede cambiar la lectura sin volver a simular. Las
  originales guardan todas las neuronas que dispararon en su corrida.
- Modo completo: 20 ensayos de 1 s; modo rápido: 10 ensayos de 0,5 s.

## Referencia, réplicas, línea base y umbral

- En GPU: una referencia (k = 0) y 12 réplicas de la original (k = 1..12),
  en modo completo y rápido, con semillas nuevas.
- Mismo método que en las Fases 1–2: la distancia de una mosca es la
  **mediana de su distancia_ref contra las 12 réplicas**; la línea base de
  cada réplica es esa mediana contra las otras 11.
- **Umbral de la lectura actual, modo completo:** 1,0, siempre que el máximo
  de la línea base de GPU quede en [0,80; 1,00] (en CPU fue 0,82–0,89). **Si
  queda fuera, el piloto se detiene solo** (`umbrales.json`, `"seguir":
  false`) y se consulta antes de seguir.
- **Las demás lecturas y el modo rápido** tienen su propia línea base, y su
  umbral es el máximo de esa línea base + 0,11 (el margen que hay en CPU entre
  el máximo, 0,89, y el umbral 1,0).

## Lecturas (fijadas antes de ver datos)

1. **actual:** las salidas de las Fases 1–2. Son **todas** las neuronas
   motoras y descendentes del modelo (anotaciones de FlyWire) más las 5
   lecturas nombradas (MN9 ×2, aBN1, aDN1, aDN2): 1 173 columnas.
2. **sin_mn9:** la actual sin MN9 ni MN9 contralateral. Tres de las cinco
   pruebas se leen sobre todo en MN9, así que esto mide cuánto del mapa es
   "lo que le pasa a MN9".
3. **amplia:** todas las neuronas que disparan en alguna original completa de
   GPU (incluye las salidas), salvo la propia neurona reemplazada.

Nota sobre la lectura amplia: el pedido original era "las neuronas motoras y
descendentes que respondan en la mosca original". Pero la lectura actual ya
incluye *todas* las motoras y descendentes, y la distancia solo usa las
características activas (con alguna tasa > 0), así que esa lectura daría
prácticamente la misma métrica que la actual. Por eso la amplia se definió
como todas las activas del cerebro. Como se guardan los conteos, la versión
literal (motoras y descendentes que responden) se puede calcular después sin
simular, si se prefiere.

## Piloto (40 moscas de una sola neurona)

Elegidas con semilla fija (20261229) antes de ver datos
(`results/fase3/piloto.csv`):

- 10 de las 49 presinápticas de MN9 de la Fase 2d: 5 que rompían solas en CPU
  y 5 que no. Se compara **solo el veredicto** con el de CPU.
- 30 activas al azar fuera de esas 49: 10 de < 1 Hz, 10 de 1–5 Hz y 10 de
  > 5 Hz.

Cada una en modo completo y rápido, con las 3 lecturas.

**Filtro rápido:** con la lectura actual, cuántas de las que rompen en modo
completo no cruzan el umbral rápido (se escapan), cuántas falsas alarmas da,
y cuánto tiempo ahorraría en el mapa (rápido para las 1 068 + completo solo
para las marcadas).

## Plan del mapa (no se lanza sin visto bueno)

**1. Mapa.** Las 1 068 activas, una por una, con (c). Según el piloto, o
todas en modo completo, o rápido para todas y completo para las marcadas (si
el filtro no deja escapar ninguna que rompa en el piloto y se escapan pocas
en general).

**2. Falsos positivos y confirmación.** Con 1 068 pruebas habrá neuronas que
crucen el umbral por azar.
- **Moscas nulas:** 50 originales más en GPU, con semillas nuevas, tratadas
  como si fueran moscas reemplazadas (mediana contra las 12 réplicas). La
  fracción que cruza el umbral estima la tasa de falsos positivos por prueba,
  p₀, y p₀ × 1 068 los esperados en el mapa.
- **Confirmación:** cada neurona que cruce el umbral (lectura actual, modo
  completo) se corre **2 veces más con semillas nuevas**. Se da por
  **confirmada** solo si las 2 nuevas también cruzan. Si las corridas son
  independientes, la tasa de falsos positivos baja a ~p₀³.
- Las otras lecturas usan las mismas moscas (no hace falta simular), con su
  umbral; la confirmación también se exige en las 2 semillas nuevas.
- **Dependencia de la batería:** cuántas confirmadas hay en cada lectura, su
  solapamiento (Jaccard) y qué prueba rompe cada una (z por prueba).

**3. ¿Predice el mapa el punto de Teseo?** En **20 órdenes aleatorios nuevos**
(semillas 100–119 de `activas_en_orden(m, "aleatorio", s)`; la Fase 2 usó la
0, 1 y 2):
- **Predicción del mapa:** el punto de Teseo es la posición (número de activas
  reemplazadas) de la **primera neurona confirmada** del mapa en ese orden.
- **Se compara con dos predicciones simples:**
  1. *constante:* la mediana de los puntos de Teseo de (c) en orden aleatorio
     de la Fase 2 (CPU, modo completo);
  2. *regla de MN9* (Fase 2d): la posición de la primera presináptica de MN9
     que dispara a más de 5 Hz en las pruebas de gusto.
- **Medición:** en GPU, modo completo, lectura actual. Se mide la distancia
  en las posiciones 1, 2, 4, 8, … hasta encontrar la primera que cruza 1,0, y
  luego se busca por bisección entre la última que no cruza y la primera que
  sí. Además se mide siempre en la posición predicha por el mapa y en la
  anterior.
- **Regla de éxito, fijada ahora:** error absoluto mediano (en número de
  neuronas) entre predicción y medición. El mapa gana si su error es menor que
  el de las dos simples **y** el intervalo del 95 % (bootstrap pareado sobre
  los 20 órdenes) de la diferencia con la mejor de ellas excluye el 0. Se
  reporta también la correlación de rangos.

**4. Repeticiones enteras en CPU** (motor oficial; solo se comparan
veredictos con la GPU, no distancias):
- todas las neuronas **confirmadas** del mapa con la lectura actual,
  reemplazadas solas, 1 semilla cada una;
- un control de las no confirmadas: 20 al azar, reemplazadas solas;
- el punto de Teseo medido de 5 de los 20 órdenes nuevos, con su propia
  búsqueda en CPU.

## Costos previstos

Con la validación de GPU (~140 s por mosca completa con lote de 128; la
rápida se medirá en el piloto) y la CPU a ~4,5–5 min por mosca completa:

| paso | moscas | GPU |
|---|---|---|
| piloto (originales + 40 × 2 modos) | 26 + 80 | ~2,5–3 h |
| mapa, todo en modo completo | 1 068 | ~42 h |
| moscas nulas | 50 | ~2 h |
| confirmación | 2 × las que crucen | ~4,5 min por neurona |
| punto de Teseo, 20 órdenes | ~150–200 | ~6–8 h |

La estimación del mapa se rehace con los tiempos y el filtro del piloto.

---

## Resultados del piloto (29-dic-2026)

Corrida en tmux (`fase3`), 23:47 → 02:28 (2,7 h). Resultados:
`results/fase3/umbrales.json`, `linea_base.csv`, `piloto_resultados.csv` y
`piloto_resumen.json`.

### Línea base y umbrales en GPU

12 réplicas más una referencia (mediana de cada réplica contra las otras 11):

| lectura | columnas | completo (mín–máx) | umbral | rápido (mín–máx) | umbral |
|---|---|---|---|---|---|
| actual | 1 173 | 0,81–0,90 | **1,00** | 0,84–0,93 | 1,045 |
| sin_mn9 | 1 171 | 0,81–0,90 | 1,01 | 0,84–0,92 | 1,034 |
| amplia | 2 623 | 0,84–0,91 | 1,019 | 0,88–0,93 | 1,037 |

El máximo de la lectura actual en completo (0,904) queda dentro de [0,80;
1,00], así que **el umbral 1,0 se mantiene**. Es un poco más alto que en CPU
(0,82–0,89 con 12 réplicas), así que el margen hasta 1,0 baja de 0,11 a 0,10.

La lectura amplia resultó tener 2 623 neuronas: las que disparan en alguna de
las 13 originales completas.

### Las 40 moscas de una neurona (modo completo)

- **Rompen 5 de 40 con la lectura actual**, y son justo las 5 presinápticas de
  MN9 que rompían en CPU. **Las 10 presinápticas de MN9 reciben el mismo
  veredicto que en CPU (10 de 10).** Ninguna de las 30 al azar rompe.
- Las 5 que rompen (distancia GPU; z por prueba en las más altas):

  | neurona | actual | sin_mn9 | amplia | pruebas con z > 1 |
  |---|---|---|---|---|
  | 21319 | 4,70 | 4,71 | 2,44 | azúcar 3,3 · amargo 3,1 · agua 2,1 |
  | 122180 (CB4058) | 1,28 | 1,28 | 1,18 | azúcar 1,3 · amargo 1,3 |
  | 100113 | 1,12 | 1,03 | **0,97** | azúcar 1,3 |
  | 99123 | 1,07 | 1,06 | 1,11 | agua 1,3 · azúcar 1,1 |
  | 94000 | 1,04 | 1,04 | **0,94** | azúcar 1,1 · agua 1,1 |

  Tres de las cinco quedan entre 1,04 y 1,12, muy cerca del umbral. Con 1 068
  pruebas, esas son exactamente las que la confirmación con semillas nuevas
  tiene que filtrar.
- **Quitar MN9 de la lectura casi no cambia nada.** Las 5 siguen rompiendo con
  sin_mn9, y la distancia apenas se mueve, salvo en 100113 (1,12 → 1,03). El
  daño en las pruebas de gusto no se ve solo en MN9: se ve en las demás
  motoras y descendentes que responden al azúcar, al amargo y al agua. Lo que
  hacía especiales a estas neuronas no era "pesar sobre la lectura MN9", sino
  estar en la vía del gusto.
- **La lectura amplia cambia el mapa.** Rompen 4: pierde 94000 y 100113, que
  bajan de 1 (el daño se diluye entre 2 623 columnas), y gana **66173**, una
  activa al azar de más de 5 Hz que no rompe con la actual (0,91) y sí con la
  amplia (1,15, sobre todo en azúcar y amargo). Esa neurona cambia la
  actividad interna del cerebro en las pruebas de gusto sin que se note en las
  salidas motoras. Con un solo caso no se puede decir más.
- Las 30 al azar quedan en 0,81–0,94 con la actual, dentro de la línea base:
  ninguna rompe. Con 30 no se puede descartar que haya pocas críticas fuera de
  la vía de MN9; para eso es el mapa.

### ¿Sirve el modo rápido como filtro? No.

Con la lectura actual y el umbral rápido (1,045):

| | |
|---|---|
| rompen en completo | 5 |
| marcadas por el modo rápido | 2 |
| **se escapan** | **3 de 5** |
| falsas alarmas | 0 |

Las tres que se escapan (94000, 99123 y 100113) quedan en 0,89–0,92 en modo
rápido, dentro de su propia línea base (0,84–0,93). Bajar el umbral rápido no
las rescataría sin marcar también moscas sin cambios. El modo rápido solo ve
los efectos grandes (21319, 2,21; CB4058, 1,24).

Ahorraría tiempo (37 s frente a 146 s por mosca; 13 h frente a 43 h para las
1 068), pero perdería la mayoría de las críticas pequeñas, que en este mapa
son la mayoría. **El mapa tiene que ir todo en modo completo.**

### Estimación del mapa (GPU, modo completo, lote de 128)

Con 146 s por mosca, medido en el piloto:

| paso | moscas | horas |
|---|---|---|
| mapa: las 1 068 activas | 1 068 (40 ya hechas) | **~41,7 h** |
| moscas nulas | 50 | ~2,0 h |
| confirmación (2 semillas por neurona que cruce) | ~2 × 15–40 | ~1,2–3,2 h |
| punto de Teseo en 20 órdenes nuevos | ~150–200 | ~6–8 h |
| **total GPU** | | **~51–55 h** |

Las repeticiones en CPU van aparte (unos 4,5–5 min por mosca), en paralelo,
siempre que no se esté midiendo velocidad.

Las 40 moscas del piloto sirven para el mapa (misma semilla por neurona,
mismo modo, mismo motor). Quedan 1 028, unos 41,7 h.
