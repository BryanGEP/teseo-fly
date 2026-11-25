"""teseo: herramientas para el proyecto "El barco de Teseo en una mosca".

Envuelve el modelo LIF del cerebro completo de Drosophila de Shiu et al. (2024),
que vive sin modificar en external/Drosophila_brain_model.
"""
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DIR_SHIU = RAIZ / "external" / "Drosophila_brain_model"
# TESEO_DATOS permite leer los datos de otra carpeta (p. ej. el disco Linux en WSL,
# mucho más rápido que /mnt/c).
DIR_DATOS = Path(os.environ.get("TESEO_DATOS", RAIZ / "data"))
DIR_RESULTADOS = RAIZ / "results"

if not (DIR_SHIU / "model.py").is_file():
    raise ImportError(
        "No se encontró el modelo de Shiu. Ejecuta:  git submodule update --init"
    )
if str(DIR_SHIU) not in sys.path:
    sys.path.insert(0, str(DIR_SHIU))
