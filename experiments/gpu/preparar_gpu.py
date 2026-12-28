"""Exporta las entradas de moscas para el motor de prueba en GPU (corre en el venv de CPU).

Usa las mismas funciones que el motor oficial para la batería, el estímulo y
los reemplazos (`bateria.condiciones`, `reemplazo.ModelosReemplazo.configurar`,
`motor._compactar`), y guarda en results/gpu/entradas/<etiqueta>.npz todo lo
que la GPU necesita: tasas de estímulo por condición, neuronas estimuladas,
configuración interna (modo, a, b, c) y las salidas medidas.

Moscas de validación (las mismas etiquetas que en la caché de CPU):
  original                                     batería original
  b_tasa_filtrada_tope_aleatorio_s0_f050p0_c   (c), 53 activas (5 %)
  b_silenciada_aleatorio_s0_f010p0_c           silenciada, 11 activas (1 %)
  crit_tasa_filtrada_tope_s0_sola122180        la crítica de la semilla 0, sola
  crit_tasa_filtrada_tope_s0_k010              las 10 anteriores (justo bajo el umbral)

Uso (en WSL, venv de CPU): python experiments/gpu/preparar_gpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments"))
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np
import pandas as pd

from fase2_barrido import activas_en_orden, configuraciones
from fase2_teseo import DIR_SAL, MODOS
from teseo.bateria import candidatos, condiciones, salidas
from teseo.motor import _compactar
from teseo.reemplazo import ModelosReemplazo
from teseo.simulacion import RUTA_COMP_630

DIR_GPU = RAIZ / "results" / "gpu"
NIVEL = "tasa_filtrada_tope"


def moscas(m: ModelosReemplazo) -> dict:
    """{etiqueta: config (o None)} de las moscas de validación."""
    por_etq = {c["etiqueta"]: c for c in configuraciones(m)}
    out = {"original": None}
    for etq in ("b_tasa_filtrada_tope_aleatorio_s0_f050p0_c", "b_silenciada_aleatorio_s0_f010p0_c"):
        c = por_etq[etq]
        out[etq] = m.configurar(c["nivel"], c["idx"])
    o = activas_en_orden(m, "aleatorio", 0)
    out["crit_tasa_filtrada_tope_s0_sola122180"] = m.configurar(NIVEL, np.array([122180]))
    out["crit_tasa_filtrada_tope_s0_k010"] = m.configurar(NIVEL, o[:10])
    return out


def exportar(etiqueta: str, config, modo_mosca: str = "completo"):
    ids = pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64")
    fly2i = {int(f): i for i, f in enumerate(ids)}
    n = len(ids)
    cand_ids = candidatos()
    cand = np.array([fly2i[c] for c in cand_ids], dtype=np.int64)
    pos = {c: k for k, c in enumerate(cand_ids)}
    conds = condiciones()
    tasas = np.zeros((len(conds), len(cand)), dtype=np.float32)
    est = np.zeros((len(conds), len(cand)), dtype=bool)
    for ci, (_, d) in enumerate(conds):
        for f, r in d.items():
            tasas[ci, pos[f]] = r
            est[ci, pos[f]] = True          # refractario 0 aunque la tasa sea 0, igual que motor.preparar
    if config is None:
        modo = np.zeros(n, np.int8)
        a = b = c = np.zeros(n, np.float32)
    else:
        modo, a, b, c = _compactar(config)
    sal = salidas().flywire_id.to_numpy().astype(np.int64)
    DIR_GPU.joinpath("entradas").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DIR_GPU / "entradas" / f"{etiqueta}.npz", cand=cand, tasas=tasas, estimulada=est,
                        condiciones=np.array([nm for nm, _ in conds]), modo=modo, a=a, b=b, c=c,
                        salidas=sal, idx_salidas=np.array([fly2i[int(i)] for i in sal], dtype=np.int64),
                        n_run=MODOS[modo_mosca]["n_run"], t_run_ms=MODOS[modo_mosca]["t_run"], n=n)
    print(f"{etiqueta}: modo≠0 en {int((modo != 0).sum())} neuronas", flush=True)


def main():
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    for etq, cfg in moscas(m).items():
        exportar(etq, cfg)


if __name__ == "__main__":
    main()
