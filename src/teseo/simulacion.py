"""Simulaciones reproducibles del modelo de Shiu et al. (2024).

Reutiliza `create_model`, `poi` y `silence` del modelo original y añade:
  * una semilla aleatoria determinista por ensayo (el original no fija semilla),
  * selección explícita del backend de Brian2 (numpy si no hay compilador C++),
  * salida en el mismo formato de tabla que `model.construct_dataframe`.
"""
from __future__ import annotations

import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import DIR_DATOS

RUTA_COMP_630 = DIR_DATOS / "2023_03_23_completeness_630_final.csv"
RUTA_CON_630 = DIR_DATOS / "2023_03_23_connectivity_630_final.parquet"


def parametros_shiu(**cambios):
    """Copia de `model.default_params` con los cambios indicados (con unidades de Brian2)."""
    import model as shiu

    p = dict(shiu.default_params)
    p.update(cambios)
    return p


def semilla_ensayo(semilla_base: int, nombre_exp: str, ensayo: int) -> int:
    """Semilla independiente y reproducible para (experimento, ensayo)."""
    ss = np.random.SeedSequence([semilla_base, zlib.crc32(nombre_exp.encode()), ensayo])
    return int(ss.generate_state(1)[0])


def _correr_ensayo(exc, exc2, slnc, ruta_comp, ruta_con, params, semilla, backend):
    import warnings

    from brian2 import Network, prefs, seed

    import model as shiu

    warnings.filterwarnings("ignore", module="brian2")
    prefs.codegen.target = backend
    seed(semilla)

    neu, syn, spk_mon = shiu.create_model(ruta_comp, ruta_con, params)
    poi_inp, neu = shiu.poi(neu, exc, exc2, params)
    syn = shiu.silence(slnc, syn)
    net = Network(neu, syn, spk_mon, *poi_inp)
    net.run(duration=params["t_run"])
    return shiu.get_spk_trn(spk_mon)


@dataclass
class Experimento:
    nombre: str
    neu_exc: list
    params: dict
    neu_exc2: list = field(default_factory=list)
    neu_slnc: list = field(default_factory=list)


def correr_experimentos(
    experimentos: list[Experimento],
    semilla_base: int = 0,
    n_proc: int = 1,
    backend: str = "numpy",
    ruta_comp: Path = RUTA_COMP_630,
    ruta_con: Path = RUTA_CON_630,
    verbose: int = 5,
) -> tuple[pd.DataFrame, float]:
    """Corre todos los ensayos de todos los experimentos en un solo pool paralelo.

    Devuelve (tabla de spikes, tiempo de pared en s). La tabla tiene columnas
    t [s], trial, flywire_id, exp_name, igual que el modelo original.
    """
    import model as shiu

    df_comp = pd.read_csv(ruta_comp, index_col=0)
    fly2i = {f: i for i, f in enumerate(df_comp.index)}
    i2fly = {i: f for f, i in fly2i.items()}

    tareas, claves = [], []
    for e in experimentos:
        exc = [fly2i[n] for n in e.neu_exc]
        exc2 = [fly2i[n] for n in e.neu_exc2]
        slnc = [fly2i[n] for n in e.neu_slnc]
        for k in range(e.params["n_run"]):
            s = semilla_ensayo(semilla_base, e.nombre, k)
            tareas.append(delayed(_correr_ensayo)(exc, exc2, slnc, str(ruta_comp), str(ruta_con), e.params, s, backend))
            claves.append(e.nombre)

    t0 = time.time()
    res = Parallel(n_jobs=n_proc, backend="loky", verbose=verbose)(tareas)
    pared = time.time() - t0

    dfs = []
    for e in experimentos:
        trenes = [r for r, c in zip(res, claves) if c == e.nombre]
        dfs.append(shiu.construct_dataframe(trenes, e.nombre, i2fly))
    return pd.concat(dfs, ignore_index=True), pared


def tasas(df_spk: pd.DataFrame, ids: list, t_run_s: float, n_run: int) -> pd.DataFrame:
    """Tasa media y desviación estándar entre ensayos [Hz] por experimento y neurona.

    A diferencia de `utils.get_rate`, incluye los ensayos con 0 spikes y las
    neuronas que no dispararon nunca (tasa 0).
    """
    filas = []
    for exp, d in df_spk.groupby("exp_name", sort=False):
        for nid in ids:
            cuenta = d.loc[d.flywire_id == nid].groupby("trial").size()
            r = np.zeros(n_run)
            r[cuenta.index.astype(int)] = cuenta.values / t_run_s
            filas.append({"exp_name": exp, "flywire_id": nid, "tasa_hz": r.mean(), "std_hz": r.std(), "n_ensayos": n_run})
    return pd.DataFrame(filas)


def n_proc_seguro(gb_por_proceso: float = 3.0) -> int:
    """Número de procesos que caben en RAM y CPU.

    Medido: cada ensayo del cerebro completo (v630, backend numpy) usa ~2,6 GB pico.
    """
    import ctypes

    class MEMSTAT(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                    ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]

    try:
        m = MEMSTAT(); m.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        disponible = m.ullAvailPhys / 2**30
    except Exception:  # no Windows
        disponible = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    por_ram = max(1, int(disponible * 0.8 / gb_por_proceso))
    return max(1, min(por_ram, (os.cpu_count() or 2) - 2))
