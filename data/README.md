# Datos

Esta carpeta **no** versiona datos; solo el script que los obtiene.

```bash
python data/descargar_datos.py          # FlyWire v630 (~90 MB), la que usa el paper
python data/descargar_datos.py --v783   # además la versión pública 783 (~104 MB)
```

| Archivo | Contenido |
|---|---|
| `2023_03_23_completeness_630_final.csv` | Lista de las 127 400 neuronas (índice = ID de FlyWire). El orden de filas define el índice de Brian2. |
| `2023_03_23_connectivity_630_final.parquet` | 14,7 M conexiones: índices pre/post, número de sinapsis, signo (neurotransmisor) y peso `Excitatory x Connectivity`. |

Origen: [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)
(commit `91bdd1e`), derivado del conectoma [FlyWire](https://flywire.ai/)
(Dorkenwald et al. 2024; Schlegel et al. 2024, *Nature*). Cada archivo se verifica por SHA-256.
