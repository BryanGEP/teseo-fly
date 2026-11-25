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


def resolver_backend(backend: str = "auto") -> str:
    """'auto' -> 'standalone' si hay compilador de C++ (Linux/WSL), si no 'numpy'."""
    from .motor import hay_compilador

    if backend == "auto":
        return "standalone" if hay_compilador() else "numpy"
    return backend


def _tabla_spikes(trenes: list[dict], nombre: str, i2fly) -> pd.DataFrame:
    """Versión vectorizada de `model.construct_dataframe` (mismas columnas)."""
    ids, ts, ens = [], [], []
    for k, tr in enumerate(trenes):
        for i, t in tr.items():
            t = np.asarray(t, dtype=float)
            ids.append(np.full(len(t), i2fly[i], dtype=np.int64))
            ts.append(t)
            ens.append(np.full(len(t), k, dtype=np.int32))
    if not ids:
        return pd.DataFrame({"t": [], "trial": [], "flywire_id": [], "exp_name": []})
    return pd.DataFrame({"t": np.concatenate(ts), "trial": np.concatenate(ens),
                         "flywire_id": np.concatenate(ids), "exp_name": nombre})


def correr_experimentos(
    experimentos: list[Experimento],
    semilla_base: int = 0,
    n_proc: int = 0,
    backend: str = "auto",
    ruta_comp: Path = RUTA_COMP_630,
    ruta_con: Path = RUTA_CON_630,
    verbose: int = 5,
) -> tuple[pd.DataFrame, float, str]:
    """Corre todos los ensayos de todos los experimentos en un solo pool paralelo.

    backend: 'auto' (recomendado), 'standalone' (C++ compilado, requiere g++),
    'numpy' o 'cython' (runtime de Brian2, como el modelo original).
    n_proc: procesos en paralelo; 0 = elegir según RAM libre y backend.

    Devuelve (tabla de spikes, tiempo de pared en s, backend usado). La tabla
    tiene columnas t [s], trial, flywire_id, exp_name, igual que el original.
    """
    backend = resolver_backend(backend)
    df_comp = pd.read_csv(ruta_comp, index_col=0)
    fly2i = {f: i for i, f in enumerate(df_comp.index)}
    i2fly = np.array(df_comp.index, dtype=np.int64)

    if backend == "standalone":
        res, claves, pared = _correr_standalone(experimentos, semilla_base, n_proc, ruta_comp, ruta_con, verbose)
    else:
        n_proc = n_proc or n_proc_seguro(GB_POR_PROCESO["numpy"])
        tareas, claves = [], []
        for e in experimentos:
            exc = [fly2i[n] for n in e.neu_exc]
            exc2 = [fly2i[n] for n in e.neu_exc2]
            slnc = [fly2i[n] for n in e.neu_slnc]
            for k in range(e.params["n_run"]):
                s = semilla_ensayo(semilla_base, e.nombre, k)
                tareas.append(delayed(_correr_ensayo)(exc, exc2, slnc, str(ruta_comp), str(ruta_con), e.params, s, backend))
                claves.append(e.nombre)
        t0 = time.perf_counter()
        res = Parallel(n_jobs=n_proc, backend="loky", verbose=verbose)(tareas)
        pared = time.perf_counter() - t0

    dfs = []
    for e in experimentos:
        trenes = [r for r, c in zip(res, claves) if c == e.nombre]
        dfs.append(_tabla_spikes(trenes, e.nombre, i2fly))
    return pd.concat(dfs, ignore_index=True), pared, backend


def _correr_standalone(experimentos, semilla_base, n_proc, ruta_comp, ruta_con, verbose):
    from .motor import _PARAMS_COMPILADOS, MoscaCompilada

    p0 = experimentos[0].params
    for e in experimentos[1:]:
        for k in _PARAMS_COMPILADOS + ("n_run",):
            if k != "n_run" and e.params[k] != p0[k]:
                raise ValueError(f"'{k}' difiere entre experimentos; con standalone deben compartir build.")
    candidatos = [n for e in experimentos for n in list(e.neu_exc) + list(e.neu_exc2)]
    mosca = MoscaCompilada(candidatos, p0, ruta_comp, ruta_con)
    if verbose:
        print(f"[standalone] compilado en {mosca.t_compilacion:.1f} s ({mosca.dir})", flush=True)

    trabajos, claves = [], []
    for e in experimentos:
        tasas_hz = {n: float(e.params["r_poi"]) for n in e.neu_exc}
        tasas_hz.update({n: float(e.params["r_poi2"]) for n in e.neu_exc2})
        args = mosca.preparar(tasas_hz, silenciar=e.neu_slnc)
        for k in range(e.params["n_run"]):
            trabajos.append((args, semilla_ensayo(semilla_base, e.nombre, k), f"{e.nombre}__{k}"))
            claves.append(e.nombre)

    n_proc = n_proc or n_proc_seguro(GB_POR_PROCESO["standalone"], TOPE_PROCESOS["standalone"])
    t0 = time.perf_counter()
    res = mosca.correr_lote(trabajos, n_proc)
    pared = time.perf_counter() - t0
    if verbose:
        print(f"[standalone] {len(trabajos)} ensayos en {pared:.1f} s con {n_proc} procesos", flush=True)
    return res, claves, pared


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


# RAM pico por proceso de simulación (cerebro completo v630, medido en Fase 1).
GB_POR_PROCESO = {"numpy": 3.0, "cython": 3.6, "standalone": 0.8}
# Por encima de ~12 procesos el backend compilado se vuelve más lento por
# contención de ancho de banda de memoria (i9-14900KF: 8 núcleos P + 16 E).
TOPE_PROCESOS = {"standalone": 12}


def _ram_disponible_gb() -> float:
    if os.name == "nt":
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                        ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]

        m = MEMSTAT()
        m.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**30
    with open("/proc/meminfo") as f:
        info = {l.split(":")[0]: int(l.split()[1]) for l in f}
    return info["MemAvailable"] / 2**20


def n_proc_seguro(gb_por_proceso: float = 3.0, tope: int | None = None) -> int:
    """Número de procesos que caben en la RAM disponible (80 %) y en la CPU."""
    por_ram = max(1, int(_ram_disponible_gb() * 0.8 / gb_por_proceso))
    n = max(1, min(por_ram, (os.cpu_count() or 2) - 2))
    return min(n, tope) if tope else n
