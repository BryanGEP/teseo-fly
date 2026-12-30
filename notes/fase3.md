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

---

## Matiz: "las críticas están en la vía del gusto" es una hipótesis

Las 5 neuronas del piloto que rompen salieron todas de las **presinápticas de
MN9**, un grupo elegido justo por estar en la vía del gusto. Las 30 al azar no
rompen, pero 30 no bastan para descartar críticas fuera de esa vía (0 de 30 es
compatible con hasta ~10 % de críticas). Además, la batería original tiene 3 de
sus 5 pruebas en el gusto, así que mide sobre todo esa vía. Por eso se amplía
la batería antes del mapa.

---

## Batería ampliada (fijada el 29-dic-2026, antes de simular reemplazos)

### Cómo se eligieron las pruebas

Se buscaron circuitos con **respaldo en la literatura** (conducta o fisiología)
y una **salida medible**, priorizando los que no son de gusto. Cada candidata se
probó en la **mosca original** (sin reemplazos), con un criterio de "reproduce"
fijado y subido antes de correr (`experiments/fase3/candidatas.py`, commit
bf68bcf; resultado en `results/fase3/candidatas.json`). Entra solo si tiene
respaldo **y** el modelo la reproduce. La elección no mira ninguna mosca
reemplazada.

**Entran (4):**

| prueba | entrada | salida | respaldo | mosca original |
|---|---|---|---|---|
| `lplc2` (escape) | 87 LPLC2 derechas | fibra gigante (DNp01) | Ache et al. 2019, *Curr Biol* 29:1073: LPLC2 da la parte de **tamaño** de la respuesta de la fibra gigante a objetos que se acercan, y sinapsa directo sobre ella | DNp01 de 43 a 131 Hz (20→200 Hz); no responde a LC16 |
| `lc4` (escape) | 45 LC4 derechas | fibra gigante (DNp01) | von Reyn et al. 2017, *Neuron*; Ache et al. 2019: LC4 da la parte de **velocidad** | DNp01 de 1 a 83 Hz; no responde a LC16 |
| `lc16` (retroceso) | 68 LC16 derechas | 4 MDN | Sen et al. 2017, *Curr Biol* 27:766: LC16 activa el retroceso a través de las MDN | MDN de 0 a 16 Hz, desde 120 Hz; no responde a LPLC2 ni a LC4 |
| `ir94e` (gusto) | 18 GRN Ir94e derechas, con azúcar fijo a 100 Hz | MN9 | Shiu et al. 2024: el modelo predice que Ir94e inhibe MN9 (Fig. 3B) y la optogenética lo confirma en la conducta (Fig. 3D) | MN9 baja de 68 a 3 Hz (Ir94e 0→200 Hz) |

Matiz de `ir94e`: Shiu dice que Ir94e fuerte "no elimina" la respuesta al
azúcar fuerte. Aquí casi la elimina, pero con azúcar a 100 Hz, no a 200.

**En las tres pruebas visuales se estimulan directamente las neuronas LC/LPLC**
con entradas de Poisson, igual que los GRN en las pruebas de gusto. **No se
estimulan los ojos ni los fotorreceptores**: la prueba mide si la vía de la
neurona de proyección visual a la neurona descendente sigue igual, no la visión.

**Descartadas (3):**
- **JON-F → aBN1 no responde** (Shiu et al. 2024, Fig. 5G–H, con imagen de
  calcio). **Falló el criterio fijado:** aBN1 debía quedar por debajo de 2 Hz y
  llega a 2,8 Hz a 200 Hz y a 5,2 Hz a 220 Hz (con JON-CE llega a 73 Hz). No se
  cambió el criterio.
- **Azúcar izquierdo → MN9** (Shiu et al. 2024, Fig. S1D). El modelo sí
  muestra la simetría que describe Shiu: el azúcar izquierdo activa más la MN9
  contralateral (50 frente a 39 Hz). Pero **en el criterio fijado las
  etiquetas de las dos MN9 estaban al revés**, y por eso el script dijo que no
  la reproducía. La etiqueta se corrigió **después de ver los datos**, y así
  consta en el script y en `candidatas.json`. No entra: su respaldo es solo del
  modelo (sin prueba experimental directa), y es otra prueba de gusto.
- **Azúcar + agua a 40 Hz** (Shiu et al. 2024, Fig. 4E). El modelo reproduce
  la sinergia (MN9 26 Hz frente a 5 + 0), pero la validación de Shiu es
  indirecta (silenciar el azúcar reduce la respuesta al agua) y sería otra
  prueba de gusto.

**¿Hay buenos candidatos fuera del gusto? Sí:** los tres visuales tienen
respaldo conductual y en el conectoma, y el modelo los reproduce con
especificidad. Su salida son neuronas descendentes que ya estaban en la lectura
actual (todas las motoras y descendentes).

### Niveles de estímulo (4 por prueba)

| prueba | niveles (Hz) |
|---|---|
| `lplc2` | 40, 80, 120, 200 |
| `lc4` | 40, 80, 120, 200 |
| `lc16` | 80, 120, 160, 200 (las MDN empiezan a responder hacia 120) |
| `ir94e` | 40, 80, 120, 160, con azúcar fijo a 100 |

Se eligieron **por costo** (16 condiciones nuevas en lugar de ~25) y **por el
rango de respuesta de la mosca original** en la prueba candidata, antes de
simular reemplazos. En `ir94e` se dejó fuera el nivel 0 que se había propuesto,
porque "azúcar 100 + Ir94e 0" es idéntica a la condición `amargo@0Hz` que ya
está en la batería. Contarla dos veces le daría el doble de peso.

Batería ampliada = la original (32 condiciones) + 16 = **48 condiciones**
(`teseo.bateria.BATERIA_AMPLIADA`). La original no cambia.

### Reglas del análisis

- **Se reporta siempre "batería original" y "batería ampliada".** La original
  son las mismas 32 condiciones de la Fase 2, ahora como sublectura de las
  moscas corridas con la ampliada. **La ampliada es la principal del mapa.**
- **Lecturas** (cada una con su línea base): `actual`, `sin_mn9` y `amplia`
  (todas las neuronas que disparan en alguna original completa, con la
  batería ampliada).
- **Línea base:** una referencia nueva y 12 réplicas de la original en GPU,
  con semillas nuevas, solo en modo completo (el piloto mostró que el rápido no
  sirve de filtro). Mismo método de la Fase 1: mediana de cada réplica contra
  las otras 11.
- **Umbrales:** el de la batería original con la lectura actual debe seguir en
  1,0 (máximo de la línea base en [0,80; 1,00]); si no, se detiene. Los demás
  (incluida la ampliada) son el máximo de su línea base + 0,11.
- **Por circuito:** cada mosca se reporta también por circuito: **gusto**
  (azúcar, amargo, agua, Ir94e), **antena** (JON-CE, todas las JON), **escape**
  (LPLC2 y LC4, que comparten la fibra gigante) y **retroceso** (LC16 → MDN).
  La distancia de un circuito es la rms de z sobre las características de sus
  condiciones (lectura actual), con su propia línea base y umbral (máximo + 0,11).
  Se dice qué circuitos y qué pruebas rompe, no solo si rompe la distancia total.
- **Moscas nulas:** 50 originales más en GPU, con semillas nuevas, tratadas
  como moscas reemplazadas. La fracción que cruza el umbral es la tasa de falsas
  alarmas. Se reporta para cada batería, lectura y circuito. **Si en alguna
  combinación de batería y lectura pasa del 5 %, se detiene y se consulta.**
- **Elegibles:** todas las neuronas salvo las de estímulo de la batería
  ampliada (ahora también LPLC2, LC4, LC16 e Ir94e) y las salidas.
- **Activas:** las elegibles que disparan en alguna condición del registro de
  la mosca original con la batería ampliada (mismo método que en la Fase 2).
- **Copias (c):** se ajustaron con las 32 condiciones originales. Antes del
  piloto se mide cuántas activas nuevas hay y qué tan bien predicen las copias
  actuales las condiciones nuevas. **Si hay que reajustarlas, se explica cómo
  afecta la comparación con la Fase 2 antes de hacerlo.**
- **Piloto repetido:** las mismas 40 neuronas con la batería ampliada, más 20
  al azar entre las activas nuevas, si las hay.
- **Estimación:** si el mapa pasa de ~65 h, se propone un recorte (por ejemplo,
  no simular las condiciones donde la neurona no dispara) solo si se comprueba
  que no cambia el resultado.

---

## Copias, control, recorte y relleno (reglas fijadas antes del piloto ampliado)

### Activas y copias

- **Activas con la batería ampliada: 2 418** (registro de la original en CPU,
  misma semilla que el registro de la Fase 2; `results/fase3/ampliada/copias.json`):
  1 053 de las 1 068 de la Fase 2 y **1 365 nuevas**. Las nuevas son casi todas
  lentas (tasa media mediana 0,1 Hz; máxima mediana 3,2 Hz), sobre todo
  centrales (925) y sin anotar (354), y disparan sobre todo en las pruebas
  visuales (LC16: 712; LPLC2: 640; LC4: 328; Ir94e: 299).
- **15 neuronas de la Fase 2 no dispararon en este registro y quedan fuera del
  mapa** (`results/fase3/ampliada/fuera_del_mapa.csv`). Todas son muy lentas en
  la Fase 2: 0,002–0,005 Hz de media (1 a 3 spikes en toda la batería). Ninguna
  está en el piloto.
- **Las copias se reajustan** con el mismo método (ReLU con tope,
  `tasa_filtrada_tope`) sobre las 48 condiciones, porque con los parámetros de
  la Fase 2 las 1 365 nuevas no tendrían copia (equivaldría a silenciarlas) y
  125 viejas superan su tope en las condiciones nuevas. En las viejas el cambio
  es pequeño (R² mediano en las 32 condiciones originales 0,979 → 0,977;
  pendiente, 8,5 % de cambio mediano), pero ya no son las mismas copias que en
  la Fase 2.

### 1. Control de copias

- Las 10 presinápticas de MN9 del piloto se corren con las **copias de la
  Fase 2** y con las **reajustadas**, con la **misma semilla de simulación**.
- **"Coinciden"** = mismo veredicto en la **batería original** (lectura
  actual, umbral 1,0) para toda neurona que quede **fuera de 0,9–1,1 en los dos
  ajustes**.
- Las que caigan dentro de 0,9–1,1 en alguno de los dos ajustes se repiten con
  **2 semillas nuevas en los dos ajustes**. Se comparan las medias de las 3
  corridas de cada ajuste contra el umbral. Si los veredictos de esas medias
  difieren, se reporta como **sensibilidad al ajuste**.

### 2. Recorte (para el mapa)

- **Regla:** cada neurona se simula solo en las condiciones donde la original
  dispara en el registro ampliado **o** su copia reajustada dispararía (tasa
  predicha > 0 con la entrada del registro). En las demás se usan los datos de
  una **mosca nula de relleno** (ver 4).
- **Validación en el piloto (60 moscas completas):** para cada mosca se arma la
  versión "recortada" reemplazando las condiciones omitidas por las de su nula
  de relleno, y se compara con la completa en las **dos baterías** (lectura
  actual).
  - **Franja:** umbral ± 0,1 (0,9–1,1 en la original). Un veredicto distinto
    **fuera de la franja** en alguna mosca invalida el recorte.
  - **Sesgo:** se reportan la diferencia media (recortada − completa), su IC
    del 95 % (t, 60 moscas) y la diferencia máxima. Hay **sesgo sistemático** si
    el IC excluye el 0 **y** la diferencia media pasa de 0,02 (una quinta parte
    del margen de 0,1).
  - Si hay un veredicto distinto fuera de la franja o sesgo sistemático, **el
    recorte no se usa** y se consulta.
  - Los circuitos se reportan también, como información.

### 3. ¿La copia dispara donde el recorte la omite?

En las moscas completas del piloto se guardan los spikes de la neurona
reemplazada. Se cuenta si la copia dispara en alguna condición que el recorte
omitiría. **Si dispara en alguna, la regla se amplía** para incluir también las
condiciones donde la original dispara en alguna de las 13 originales de GPU, y
se vuelve a comprobar. Si aun así dispara, se consulta.

### 4. Relleno

- Las nulas de **falsas alarmas** (k = 1001–1050) y las de **relleno**
  (k = 2001 en adelante) son conjuntos separados.
- Cada mosca recibe una nula de relleno **al azar con semilla fija**
  (20261231).
- **Piloto:** 20 nulas de relleno para 60 moscas (3 por nula).
- **Mapa:** 50 nulas de relleno para 2 418 neuronas (~48 por nula). Las moscas
  que comparten una nula comparten el ruido de las condiciones omitidas, así
  que **sus errores no son independientes**. Eso no cambia la tasa de falsas
  alarmas de cada una, pero sí la correlación entre ellas. Las 30 nulas
  adicionales entran en la estimación.

### 5. Confirmación del mapa

Siempre con **moscas completas, sin recorte**, y **2 semillas nuevas** por
neurona que cruce el umbral. Sus horas se estiman con la fracción que rompe en
el piloto más la tasa de falsas alarmas medida en las nulas.

### Desbordes raros de actividad (observación)

En una de las réplicas originales nuevas, un solo ensayo (Ir94e a 160 Hz) tuvo
173 000 spikes frente a una mediana de 9 400. **También ocurre en el motor de
CPU** (1 de 200 ensayos de esa condición, 3,8 veces la mediana en las salidas;
en GPU, 0 de 200), así que es dinámica del modelo y no un error de la GPU. Las
moscas nulas miden su efecto en las falsas alarmas. No se excluyen ensayos.

---

## Ensayos desbocados: definición y análisis de sensibilidad (fijado antes de ver las nulas)

Escrito el 29-dic-2026, con las nulas de falsas alarmas todavía corriendo y sin
haber mirado ninguna nula, ninguna línea base ampliada ni ninguna mosca del
piloto ampliado.

1. **Los resultados principales incluyen todos los ensayos.** Nada de lo que
   sigue cambia el análisis principal; es una comprobación aparte.

2. **Definición de "ensayo desbocado":** un ensayo cuyo **total de spikes de
   todo el cerebro** (las neuronas guardadas más el total de las no guardadas)
   pasa de **3 veces la mediana** de ese total en esa misma condición, calculada
   sobre los 260 ensayos de las 13 originales de GPU (referencia y 12 réplicas).
   Es el mismo factor que se usó para comparar CPU y GPU. Se cuentan por
   condición en las originales, en las nulas (falsas alarmas y relleno) y en
   las moscas con reemplazo.

3. **Análisis de sensibilidad: media recortada al 10 %.** Para cada mosca,
   condición y característica se quitan los 2 ensayos más altos y los 2 más
   bajos de los 20, y la media y la varianza de la distancia se calculan con los
   16 restantes (`n` = 16 en la fórmula de z). Con ese mismo método se
   recalculan la línea base, los umbrales (mismas reglas: 1,0 para la original
   si su máximo queda en [0,80; 1,00]; máximo + 0,11 en lo demás), las falsas
   alarmas y los veredictos del piloto.
   - **Por qué no la mediana:** con tasas bajas, la mayoría de las
     características tienen 0, 1 o 2 spikes por ensayo, y la mediana entre
     ensayos se vuelve casi siempre 0 o un entero. Se perdería la información
     de las neuronas lentas, que son la mayoría de las salidas. La media
     recortada conserva 16 de los 20 ensayos y elimina el ensayo desbocado, que
     suele ser el más alto en todas las características de su condición.
   - La varianza recortada subestima la varianza real, pero se aplica igual a
     las réplicas, a las nulas y a las moscas, y los umbrales se recalculan con
     el mismo método, así que la comparación es consistente.

4. **¿Sube el umbral el ensayo de `original_s1`?** Se recalculan la línea base y
   el umbral de la batería ampliada **quitando solo ese ensayo** (19 ensayos en
   esa condición de esa réplica) y se reporta la diferencia con el umbral
   principal. **Si algún veredicto (del piloto o de las nulas) cambia entre el
   análisis principal y el recortado, se avisa antes del mapa.**

5. **¿Algún reemplazo hace más frecuentes los desbordes?** Con la frecuencia
   de desbordes en las originales y las nulas como referencia (p₀), para cada
   mosca reemplazada se calcula la probabilidad binomial de ver al menos sus
   desbordes en sus 960 ensayos. Se marca si esa probabilidad es menor que
   0,05 dividido entre el número de moscas reemplazadas (Bonferroni). Las
   marcadas se reportan aparte: podría ser un efecto real del reemplazo y no
   ruido.
