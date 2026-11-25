# El barco de Teseo en una mosca

> Si reemplazas, una por una, las neuronas de un cerebro por versiones más
> simples, ¿en qué momento deja de ser el mismo cerebro?

## Pregunta de investigación

Partimos del modelo *leaky integrate-and-fire* (LIF) del cerebro completo de
*Drosophila melanogaster* de **Shiu et al. (2024, *Nature*)**, construido sobre
el conectoma de **FlyWire** (unas 127 000 neuronas y 15 millones de conexiones).
Ese modelo predice correctamente varios circuitos sensoriomotores, por ejemplo
que activar neuronas gustativas de azúcar hace disparar a la motoneurona MN9
de alimentación.

El proyecto reemplaza neuronas del modelo de forma gradual por versiones
simplificadas (menos parámetros, dinámica lineal, respuestas promedio,
eliminación de conexiones débiles…) y mide:

1. **¿Cuándo deja de ser "la misma mosca"?** Qué fracción de neuronas, y de
   qué tipo, se puede simplificar antes de que cambien las respuestas
   conductualmente relevantes (alimentación, aseo, rechazo de amargo…).
2. **¿Importa el orden?** Si reemplazar primero las neuronas periféricas, las
   centrales o las más conectadas da curvas de degradación distintas.
3. **¿Es gradual o hay un umbral?** Si la identidad funcional se pierde poco a
   poco o colapsa en una transición abrupta.

"La misma mosca" se va a definir operacionalmente, comparando el modelo
modificado contra el original en un conjunto fijo de experimentos de
activación y silenciamiento del paper.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Base del repo y reproducción de un resultado del paper (azúcar → MN9) | ✅ hecho |
| 1 | Definir la métrica de "misma mosca" y la batería de pruebas | pendiente |
| 2 | Reemplazos graduales | pendiente |

Ver [`notes/fase0.md`](notes/fase0.md) para los detalles y tiempos de la Fase 0.

## Estructura

```
src/teseo/        código propio (envoltorio reproducible del modelo de Shiu)
experiments/      scripts de cada experimento (uno por archivo)
data/             script de descarga; los datos no se versionan
results/          salidas; solo se versionan figuras y resúmenes pequeños
notes/            bitácora de investigación
external/         modelo original de Shiu et al. (submódulo git, sin modificar)
```

## Instalación

Probado en Windows 11 con Python 3.11.

```bash
git clone --recurse-submodules <url-de-este-repo>
cd teseo-fly
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # en Linux/macOS: .venv/bin/pip
python data/descargar_datos.py                    # ~90 MB, verifica SHA-256
```

Con conda: `conda env create -f environment.yml`.

**Nota sobre rendimiento:** sin compilador de C++ (MSVC en Windows, gcc/clang
en Linux/macOS), Brian2 usa el backend `numpy`. Es el que usamos aquí y alcanza:
~13 s de CPU por cada segundo simulado del cerebro completo y ~2,6 GB de RAM por
proceso. Con 32 GB de RAM caben unos 5–7 ensayos en paralelo.

## Uso

```bash
# Fase 0: protocolo del paper (20 frecuencias × 30 ensayos × 1 s), semilla fija
python experiments/fase0_azucar_mn9.py

# versión rápida para probar (pocos minutos)
python experiments/fase0_azucar_mn9.py --t-run 250 --n-run 10 --freqs 50 100 150 200
```

La salida queda en `results/fase0/`: `azucar_mn9.png` (figura),
`azucar_mn9_tasas.csv` (tasas de MN9) y `metadatos.json` (semilla, versiones,
tiempos). La tabla completa de spikes (`*.parquet`) no se versiona.

### Reproducibilidad

El modelo original no fija semilla. `teseo.simulacion` asigna a cada ensayo
una semilla derivada de `(semilla base, nombre del experimento, número de
ensayo)` con `numpy.random.SeedSequence`, así que el resultado no depende del
orden en que el pool paralelo ejecuta los ensayos. Verificado: la misma
semilla produce trenes de spikes idénticos.

## Créditos

- **Modelo:** Shiu, P. K., Sterne, G. R., Spiller, N., *et al.* & Scott, K. (2024).
  *A Drosophila computational brain model reveals sensorimotor processing.*
  **Nature**, 634, 210–219. https://doi.org/10.1038/s41586-024-07763-9
  — Código: [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)
  (licencia MIT, © 2023 Philip Shiu y Nico Spiller), incluido sin modificar
  como submódulo en `external/`.
- **Conectoma:** FlyWire Consortium. Dorkenwald, S. et al. (2024). *Neuronal
  wiring diagram of an adult brain.* **Nature**, 634, 124–138; Schlegel, P. et al.
  (2024). *Whole-brain annotation and multi-connectome cell typing of
  Drosophila.* **Nature**, 634, 139–152. https://flywire.ai
- **Simulador:** Stimberg, M., Brette, R., & Goodman, D. F. M. (2019).
  *Brian 2, an efficient and flexible simulator for spiking neural networks.*
  **eLife**, 8, e47314. https://briansimulator.org
- **Asistente de investigación:** [Claude](https://www.anthropic.com/claude)
  (Anthropic) ayudó a revisar el modelo original, montar la estructura del
  repo, escribir el código y correr la reproducción de la Fase 0. Las
  decisiones de investigación y la interpretación de los resultados son del
  autor.

## Licencia

El código de este repositorio está bajo licencia [MIT](LICENSE). El modelo de
Shiu et al. en `external/` conserva su propia licencia MIT. Los datos de
FlyWire están sujetos a los términos de uso de FlyWire.
