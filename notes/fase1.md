# Fase 1B: ¿qué es "la misma mosca"?

Fecha: 2026-11-24 · Backend: C++ compilado en WSL · Semilla base: 20261124

## Batería de referencia (`src/teseo/bateria.py`)

Son cinco pruebas dosis-respuesta tomadas de circuitos del paper de Shiu et al.
(2024). Suman 32 condiciones; cada una son 20 ensayos de 1 s.

| Prueba | Estímulo (variable) | Fijo | Frecuencias [Hz] | Lecturas nombradas | Fig. del paper |
|---|---|---|---|---|---|
| `azucar` | 21 GRN de azúcar (der.) | — | 20, 40, 60, 80, 100, 150, 200 | MN9, MN9 contra | 1 |
| `amargo` | 21 GRN de amargo (der.) | azúcar a 100 Hz | 0, 20, 40, 80, 120, 160, 200 | MN9, MN9 contra | 3A |
| `agua` | 18 GRN de agua (der.) | — | 40, 80, 120, 160, 200, 260 | MN9, MN9 contra | 4 |
| `jo_ce` | 70 JON-CE | — | 40, 80, 120, 160, 200, 220 | aBN1, aDN1, aDN2 | 5G |
| `jo_todas` | 146 JON (CE + F + D_m) | — | 40, 80, 120, 160, 200, 220 | aDN1, aDN2, aBN1 | 5B–D |

**Neuronas de salida medidas (1 173):** todas las `descending` (1 086) y `motor` (85)
de las anotaciones de FlyWire (Schlegel et al. 2024) cuyo ID existe en la v630,
más aBN1 (interneurona) y la MN9 contralateral (su ID de la v630 no está en las
anotaciones de la v783). Las anotaciones usan IDs de la v783, pero las neuronas
no editadas entre versiones conservan su ID: así se recuperan el 83 % de las
descendentes y el 77 % de las motoras.

Las IDs de amargo, agua, Ir94e y JON se extrajeron del `figures.ipynb` de Shiu con
un script, no a mano. La batería reproduce cualitativamente las figuras del paper:

- **azúcar:** MN9 se activa a partir de ~40 Hz y llega a 92 Hz a 200 Hz.
- **amargo:** con el azúcar fijo a 100 Hz, el amargo suprime MN9 (67 → 11 Hz a 80 Hz de amargo, ~0 a partir de 120 Hz).
- **agua:** MN9 responde, pero necesita más estímulo que con azúcar (umbral ~120–160 Hz; 53 Hz a 260 Hz).
- **aseo:** JON-CE activa aBN1 (73 Hz) y, más débilmente, aDN1 y aDN2 (~32–38 Hz).

## La huella

La **huella** de una mosca es el vector de tasas medias de las 1 173 salidas en las
32 condiciones: 37 536 números. Solo ~2 200 son distintos de 0 en alguna mosca
(las *características activas*). Las métricas usan solo esas, porque los ceros
compartidos inflarían artificialmente la similitud.

## Métricas (`src/teseo/identidad.py`)

1. **Pearson:** correlación entre huellas (características activas).
2. **Distancia normalizada (rms z):** para cada característica,
   z = (media_A − media_B) / √(var_A/n_A + var_B/n_B + piso). Se reporta √(media de z²).
   La varianza sale de los propios ensayos de cada mosca. El piso (1 Hz²/n)
   cubre las características deterministas. Si las dos son la misma mosca, se espera ~1.
3. **Clasificador:** regresión logística con L2, sobre 10 componentes principales
   ajustados solo en el pliegue de entrenamiento. Validación cruzada estratificada
   de 5 pliegues × 20 repeticiones. Cada muestra es un "pseudo-ensayo" (el ensayo k
   de todas las condiciones). Hay 40 muestras por comparación (20 de cada mosca).

Probadas con datos sintéticos de resultado conocido (`tests/test_identidad.py`).

## Línea base: original vs. original (6 semillas, 15 pares)

| Métrica | Mediana | Rango | Interpretación |
|---|---|---|---|
| Pearson | 0,9994 | 0,9991 – 0,9996 | casi idénticas |
| Distancia z | 0,83 | 0,75 – 0,89 | < 1: el piso y los conteos discretos hacen la métrica algo conservadora |
| Clasificador | 0,49 | **0,33 – 0,58** | al azar, pero con mucha dispersión (solo 40 muestras) |

## Prueba de sanidad: silenciar neuronas de azúcar (6 comparaciones c/u)

| Modificación | Pearson | Distancia z | Clasificador | ¿Fuera del rango de la línea base? |
|---|---|---|---|---|
| 50 % de las GRN de azúcar silenciadas (10 de 21) | 0,875 | **12,7** | 1,00 | sí, en las 3 métricas |
| 100 % de las GRN de azúcar silenciadas | 0,584 | **26,5** | 1,00 | sí, en las 3 métricas |

- Con 100 %, MN9 queda en 0 en todas las condiciones de azúcar y de amargo+azúcar.
  Con 50 %, la curva de azúcar se desplaza a la derecha (59 Hz a 200 Hz, frente a 92).
- **Especificidad:** las pruebas de aseo (JON → aBN1, aDN1, aDN2) no cambian. Agua → MN9
  cambia apenas (53 → 49,5 Hz a 260 Hz).
  Las métricas detectan un daño **localizado** en un circuito, no un deterioro global.

![](../results/fase1/identidad.png)

## ¿Qué métrica es más confiable?

**La distancia normalizada (rms z)**, por cuatro razones:

1. **Está calibrada por construcción.** Su valor esperado para "misma mosca" es
   ~1 (medido: 0,75–0,89) y no necesita un modelo aprendido.
2. **Es graduada.** Separa 50 % (12,7) de 100 % (26,5) con mucho margen, y las seis
   comparaciones de cada grupo caen en un rango estrecho (±2 %).
3. **Es interpretable por partes.** El z de cada característica dice *qué* salida y
   *en qué condición* cambió, lo que va a servir en la Fase 2 para ver qué se pierde primero.
4. **Es barata.** La varianza sale de los ensayos de cada mosca, así que una sola
   corrida de la mosca modificada basta para compararla.

Las otras dos tienen problemas concretos:
- **Pearson** está saturada en la línea base (0,9991–0,9996). Detecta bien cambios
  grandes, pero no está normalizada por el ruido. Además la dominan las salidas de
  tasa alta: un cambio en una neurona que dispara poco apenas la mueve.
- **El clasificador** satura en 1,0 con cualquier cambio visible, así que no distingue
  50 % de 100 %. Con 40 muestras, su línea base es muy ruidosa (0,33–0,58): una
  precisión de 0,6 no prueba nada. Sirve como **prueba binaria** ("¿se puede
  distinguir?"), útil cerca del umbral, pero no para medir distancia.

**Propuesta para la Fase 2:**
- Usar la distancia z como métrica principal, con umbral de "misma mosca" = máximo
  de la línea base (0,89) o, más conservador, 1,0.
- Reportar Pearson como respaldo.
- Usar el clasificador solo para confirmar los casos cercanos al umbral, con más
  ensayos (p. ej. 50 por mosca) para bajar su ruido.

## Limitaciones y pendientes

- Solo hay 6 réplicas, así que la línea base tiene 15 pares, que no son
  independientes (comparten moscas). Para umbrales finos convendría usar 10 o más
  réplicas (~3 min cada una).
- La rms z promedia ~2 200 características, así que un cambio en *una sola* salida
  puede diluirse. Conviene reportar también el máximo |z| o la fracción de |z| > 3
  por prueba.
- Faltan circuitos de la Fig. 3B (Ir94e, que ya está en `neuronas.py`) y del lado
  izquierdo. Todas las lecturas nombradas son del paper. El resto de las salidas no
  tiene validación conductual directa.
- Los IDs v630 vs. v783 dejan fuera ~17 % de las descendentes y ~23 % de las motoras.
  Se podría recuperar con el mapeo de versiones de CAVE, que requiere cuenta de FlyWire.

## Tiempos

- Cada mosca (640 ensayos de 1 s) tarda ~3 min; la calibración completa (8 moscas), 24 min.
- Con numpy en Windows (~4,8 s efectivos por ensayo con 5 procesos), eso sería ~7 h.
