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
| 1A | Acelerar la simulación (C++ compilado en WSL, ~17× más rápido) | ✅ hecho |
| 1B | Batería de comportamientos, "huella" de la mosca y métricas de identidad | ✅ hecho |
| 2 | Reemplazos graduales: 4 niveles de neurona simplificada, órdenes y barrido piloto | ✅ hecho |
| 2b | Arreglo del nivel "tasa": tope, entrada filtrada y disparo regular | ✅ hecho |
| 2c | Barrido completo sobre las 1 068 activas (4 órdenes, 3 semillas): punto de Teseo en 6–44 neuronas | ✅ hecho |
| 2d | Neuronas críticas (presinápticas de MN9), copia aislada de verdad y techo de ruido: "copia local buena, red peor" (observación, no mecanismo) | ✅ hecho |
| — | Motor de prueba en GPU (PyTorch), validado contra el de CPU; no es el oficial | ver [`notes/gpu.md`](notes/gpu.md) |

Bitácoras: [`notes/fase0.md`](notes/fase0.md), [`notes/fase1_velocidad.md`](notes/fase1_velocidad.md),
[`notes/fase1.md`](notes/fase1.md), [`notes/fase2.md`](notes/fase2.md).

## Estructura

```
src/teseo/        código propio
  simulacion.py     correr experimentos (backend numpy o compilado), semillas
  motor.py          motor C++ compilado (Brian2 cpp_standalone)
  bateria.py        batería de comportamientos de referencia y neuronas de salida
  identidad.py      métricas de "¿es la misma mosca?"
tests/            pruebas (python tests/test_identidad.py)
experiments/      scripts de cada experimento (uno por archivo)
data/             script de descarga; los datos no se versionan
results/          salidas; solo se versionan figuras y resúmenes pequeños
notes/            bitácora de investigación
external/         modelo original de Shiu et al. (submódulo git, sin modificar)
```

## Instalación

Probado en Windows 11 con Python 3.11 (numpy) y en WSL Ubuntu 24.04 (C++ compilado).

```bash
git clone --recurse-submodules <url-de-este-repo>
cd teseo-fly
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # en Linux/macOS: .venv/bin/pip
python data/descargar_datos.py                    # ~90 MB, verifica SHA-256
```

Con conda: `conda env create -f environment.yml`.

### Correr en WSL (modo rápido, recomendado)

Sin compilador de C++, Brian2 usa numpy: ~13,7 s por ensayo de 1 s. En WSL
(Ubuntu) con `g++`, el proyecto compila el modelo a C++ una sola vez y cada
ensayo tarda ~1,9 s. Con 12 procesos en paralelo, el barrido de la Fase 0 baja
de 48 a 2,8 min. Los resultados son estadísticamente equivalentes (ver
[`notes/fase1_velocidad.md`](notes/fase1_velocidad.md)).

Instalación (una sola vez):

```powershell
wsl --install -d Ubuntu-24.04 --no-launch
wsl -d Ubuntu-24.04 -u root -- bash -lc "apt-get update && apt-get install -y build-essential curl git"
wsl -d Ubuntu-24.04 -u root -- bash -lc "curl -LsSf https://astral.sh/uv/install.sh | sh"
# clon en el disco Linux, solo para el entorno y los datos (leer desde /mnt/c es lento)
wsl -d Ubuntu-24.04 -u root -- bash -lc "source ~/.local/bin/env && git clone --recurse-submodules /mnt/c/Users/<tu-usuario>/Downloads/teseo-fly ~/teseo-fly && cd ~/teseo-fly && uv venv --python 3.11 .venv && uv pip install --python .venv -r requirements.txt && .venv/bin/python data/descargar_datos.py"
```

Uso: el código se ejecuta desde el repo de Windows y los datos se leen del disco Linux:

```powershell
wsl -d Ubuntu-24.04 -u root -- bash -lc "export TESEO_DATOS=/root/teseo-fly/data; cd /mnt/c/Users/<tu-usuario>/Downloads/teseo-fly && /root/teseo-fly/.venv/bin/python experiments/fase1_identidad.py"
```

`backend="auto"` (el predeterminado) elige el modo compilado si encuentra `g++`
y numpy si no, así que los mismos scripts funcionan en Windows (lento) y en WSL (rápido).
Los binarios compilados se guardan en `~/.cache/teseo/build` (o en `TESEO_BUILD`).

| | numpy · Windows | C++ · WSL |
|---|---|---|
| Ensayo de 1 s | 13,7 s | 1,9 s |
| RAM por proceso | 2,6 GB | 0,66 GB |
| Procesos en paralelo (32 GB) | 5 | 12 (óptimo) |

## Uso

```bash
# Fase 0: protocolo del paper (20 frecuencias × 30 ensayos × 1 s), semilla fija
python experiments/fase0_azucar_mn9.py

# Fase 1: velocidad y calibración de "la misma mosca"
python experiments/fase1_velocidad.py --help
python experiments/fase1_identidad.py

# Fase 2: neuronas de reemplazo y barrido piloto (en WSL)
python experiments/fase2_teseo.py base --modo rapido --n 12
python experiments/fase2_teseo.py ajustar
python experiments/fase2_teseo.py validar
python experiments/fase2_teseo.py piloto --estimar   # estima el tiempo antes de lanzar
python experiments/fase2_teseo.py piloto
python experiments/fase2_teseo.py analizar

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
- **Anotaciones de neuronas** (clases motora/descendente): Schlegel et al. (2024),
  [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations),
  commit `a83b277`; se descargan, no se redistribuyen.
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
