"""Techo de ruido del R² por neurona: la mosca original contra sí misma con otras semillas.

Corre 2 registros de la mosca original en modo completo (20 ensayos de 1 s por
condición, mismo motor de CPU) con semillas que no se usaron antes
(semilla_replica(20) y semilla_replica(21); las réplicas usan 0–11) y los guarda
en results/fase2/registros/original_s20.npz y original_s21.npz.

El R² de una corrida original frente al registro de referencia
(registros/original.npz, el mismo que se usa para el R² dentro de la red) es el
máximo que puede dar cualquier copia: lo que falta para 1 es solo ruido de conteo.

Uso (en WSL, venv de CPU): python experiments/fase2_techo_ruido.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from fase2_teseo import DIR_SAL, semilla_replica

SEMILLAS_RUIDO = (20, 21)


def registro_original(k: int):
    ruta = DIR_SAL / "registros" / f"original_s{k}.npz"
    if ruta.exists():
        return np.load(ruta)["R"]
    from teseo.bateria import correr_bateria

    print(f">>> registro original_s{k} (semilla {semilla_replica(k)})", flush=True)
    _, R, _, CV = correr_bateria(f"reg_original_s{k}", semilla_replica(k), n_run=20, t_run_ms=1000.0,
                                 registrar=True, isi=True)
    np.savez_compressed(ruta, R=R, CV=CV)
    return R


def main():
    for k in SEMILLAS_RUIDO:
        registro_original(k)
    print("listo", flush=True)


if __name__ == "__main__":
    main()
