"""Variación entre semillas en CPU de las moscas reemplazadas de la validación de GPU.

El criterio (b) de la validación compara la diferencia GPU − CPU de distancia_ref
de cada mosca con la diferencia entre semillas de la MISMA mosca en CPU. Ese dato
no existía (en el barrido cada semilla cambia también qué neuronas se reemplazan),
así que aquí se corre cada una de las 4 moscas reemplazadas 2 veces más en CPU,
modo completo, mismo motor oficial, con semillas nuevas.

Guarda results/fase2/moscas/completo/<etiqueta>_cpu{k}.npz (k = 1, 2); la corrida
original de cada mosca es <etiqueta>.npz.

Uso (en WSL, venv de CPU): python experiments/gpu/semillas_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments"))
sys.path.insert(0, str(RAIZ / "experiments" / "gpu"))
sys.path.insert(0, str(RAIZ / "src"))

from fase2_teseo import DIR_SAL, SEMILLA, mosca
from preparar_gpu import moscas
from teseo.reemplazo import ModelosReemplazo

SEMILLAS_EXTRA = (1, 2)


def main():
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    for etq, cfg in moscas(m).items():
        if cfg is None:
            continue
        for k in SEMILLAS_EXTRA:
            mosca(f"{etq}_cpu{k}", "completo", SEMILLA + 700_000 + 1000 * k, config=cfg)
    print("listo", flush=True)


if __name__ == "__main__":
    main()
