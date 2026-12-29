"""Fase 3: exporta lo que necesita el motor GPU y elige el piloto (venv de CPU, sin simular).

Escribe results/fase3/entradas.npz:
  cand, tasas, estimulada, condiciones   batería (como experiments/gpu/preparar_gpu.py)
  salidas, idx_salidas                   lectura actual (motoras + descendentes + 5 nombradas)
  idx_mn9                                MN9 y MN9 contralateral (índices de Brian)
  activas                                las 1 068 activas elegibles (índices de Brian)
  modo, a, b, c                          parámetros internos de (c) de cada activa (motor._compactar)
  tasa_media                             tasa media en la original (Hz)
  n                                      neuronas del modelo
y results/fase3/piloto.csv: las 40 neuronas del piloto, elegidas con una semilla
fija antes de ver datos de la Fase 3:
  - 5 presinápticas de MN9 que rompen solas en CPU y 5 que no (Fase 2d, parte 2);
  - 30 activas al azar fuera de esas 49: 10 de < 1 Hz, 10 de 1–5 Hz y 10 de > 5 Hz.

Uso (WSL, venv de CPU): python experiments/fase3/preparar.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments"))
sys.path.insert(0, str(RAIZ / "experiments" / "gpu"))
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np
import pandas as pd

from fase2_teseo import DIR_SAL
from teseo.bateria import LECTURAS
from teseo.motor import _compactar
from teseo.reemplazo import ModelosReemplazo, elegibles
from teseo.simulacion import RUTA_COMP_630

DIR_F3 = RAIZ / "results" / "fase3"
NIVEL = "tasa_filtrada_tope"
SEMILLA_PILOTO = 20261229


def main():
    import preparar_gpu as pg

    DIR_F3.mkdir(parents=True, exist_ok=True)
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    e = elegibles()
    act = e[m.activa[e]]
    # parámetros (c) de cada activa: una config con todas reemplazadas da los mismos valores por neurona
    modo, a, b, c = _compactar(m.configurar(NIVEL, act))
    ids = pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64")
    fly2i = {int(f): i for i, f in enumerate(ids)}
    # batería: reutiliza el exportador de la validación de GPU sobre la original
    pg.exportar("_fase3_base", None)
    base = dict(np.load(pg.DIR_GPU / "entradas" / "_fase3_base.npz"))
    (pg.DIR_GPU / "entradas" / "_fase3_base.npz").unlink()
    np.savez_compressed(DIR_F3 / "entradas.npz", **{k: base[k] for k in ("cand", "tasas", "estimulada", "condiciones",
                                                                         "salidas", "idx_salidas", "n")},
                        idx_mn9=np.array([fly2i[LECTURAS["MN9"]], fly2i[LECTURAS["MN9_contra"]]]),
                        activas=act, modo=modo[act], a=a[act], b=b[act], c=c[act], tasa_media=m.r_media[act])

    rng = np.random.default_rng(SEMILLA_PILOTO)
    mn9 = pd.read_csv(DIR_SAL / "critica" / "presinapticas_mn9.csv")
    rompen = mn9[mn9.rompe.astype(bool)].indice.to_numpy()
    no_rompen = mn9[~mn9.rompe.astype(bool)].indice.to_numpy()
    filas = [{"indice": int(i), "grupo": "mn9_rompe"} for i in rng.choice(rompen, 5, replace=False)]
    filas += [{"indice": int(i), "grupo": "mn9_no_rompe"} for i in rng.choice(no_rompen, 5, replace=False)]
    resto = np.setdiff1d(act, mn9.indice.to_numpy())
    tasa = m.r_media[resto]
    for lo, hi, nombre in ((0, 1, "azar_<1Hz"), (1, 5, "azar_1-5Hz"), (5, np.inf, "azar_>5Hz")):
        pool = resto[(tasa >= lo) & (tasa < hi)]
        filas += [{"indice": int(i), "grupo": nombre} for i in rng.choice(pool, 10, replace=False)]
    p = pd.DataFrame(filas)
    p["tasa_media_hz"] = m.r_media[p.indice]
    cpu = mn9.set_index("indice")
    p["distancia_ref_cpu"] = p.indice.map(cpu.distancia_ref)
    p["rompe_cpu"] = p.indice.map(cpu.rompe)
    p.to_csv(DIR_F3 / "piloto.csv", index=False)
    print(p.groupby("grupo").size().to_string())
    print(f"activas: {len(act)}; salidas: {len(base['salidas'])}")


if __name__ == "__main__":
    main()
