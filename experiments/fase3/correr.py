"""Fase 3 en GPU: originales (referencia + 12 réplicas) y moscas de una sola neurona (c).

Corre en el venv de GPU (/root/teseo-fly/.venv-gpu) con PATH limpio. Lote de 128.
Lee results/fase3/entradas.npz (de preparar.py).

Cada mosca se guarda en results/fase3/moscas/<modo>/<etiqueta>.npz con los
CONTEOS de spikes por ensayo de un conjunto de neuronas, para poder cambiar la
lectura sin volver a simular:
  idx      (J,)          índices de Brian guardados
  cuentas  (C, n_run, J) uint16
  fuera    (C, n_run)    spikes de todas las neuronas que no están en idx
  modo_mosca, n_run, t_run_ms, semilla, segundos, reemplazada (−1 = original)
Originales: se guardan todas las neuronas que dispararon en esa corrida, más
las salidas. Moscas de una neurona: el conjunto fijo activas_ref.npy (todas las
que dispararon en alguna original completa, más las salidas), que escribe
`analizar.py base`.

Subcomandos:
  originales            referencia (k = 0) y 12 réplicas (k = 1..12), en modo completo y rápido
  piloto                las 40 neuronas de results/fase3/piloto.csv, en modo completo y rápido
  nulas                 50 originales más (k = 1001..1050), solo modo completo (batería ampliada)

Variables de entorno (batería ampliada): FASE3_DIR=results/fase3/ampliada,
FASE3_SEMILLA=20261231 (semillas nuevas), FASE3_MODOS=completo y
FASE3_PILOTO=<csv con columna indice> (por defecto <FASE3_DIR>/piloto.csv).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments" / "gpu"))

import numpy as np
import pandas as pd
import torch

from motor_gpu import Ensayos, pasos

DIR_F3 = RAIZ / os.environ.get("FASE3_DIR", "results/fase3")
LOTE = 128
MODOS = {"completo": {"n_run": 20, "t_run_ms": 1000.0}, "rapido": {"n_run": 10, "t_run_ms": 500.0}}
SEMILLA = int(os.environ.get("FASE3_SEMILLA", 20261229))
MODOS_A_CORRER = tuple(os.environ.get("FASE3_MODOS", "completo,rapido").split(","))
N_NULAS = 50
N_REPLICAS = 12


def semilla_original(k, modo):
    return SEMILLA + 100 * k + (50 if modo == "rapido" else 0)


def semilla_neurona(indice, modo):
    return SEMILLA + 1_000_000 + 2 * int(indice) + (1 if modo == "rapido" else 0)


def entradas(copias: str | None = None):
    """Entradas de la batería; si existe <DIR_F3>/<copias> (por defecto copias.npz), agrega las copias (c)."""
    d = dict(np.load(DIR_F3 / "entradas.npz"))
    ruta = DIR_F3 / (copias or "copias.npz")
    if ruta.exists():
        d.update(dict(np.load(ruta)))
    return d


def config(d, indice: int | None):
    """(modo, a, b, c) de largo N: todo original salvo, si se da, una activa en (c)."""
    n = int(d["n"])
    modo = np.zeros(n, np.int8)
    a = np.zeros(n, np.float32)
    b = np.zeros(n, np.float32)
    c = np.zeros(n, np.float32)
    if indice is not None:
        j = int(np.flatnonzero(d["activas"] == indice)[0])
        modo[indice], a[indice], b[indice], c[indice] = d["modo"][j], d["a"][j], d["b"][j], d["c"][j]
    return modo, a, b, c


def correr_mosca(mot, d, cfg, modo_mosca: str, semilla: int):
    """Conteos (C, n_run, N) en la CPU (int32) y segundos de GPU."""
    nr, t_ms = MODOS[modo_mosca]["n_run"], MODOS[modo_mosca]["t_run_ms"]
    C = len(d["condiciones"])
    trabajos = [(ci, k) for ci in range(C) for k in range(nr)]
    out = np.zeros((C, nr, int(d["n"])), np.int32)
    modo, a, b, c = cfg
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for j in range(0, len(trabajos), LOTE):
        tr = trabajos[j:j + LOTE]
        B = len(tr)
        cs = [ci for ci, _ in tr]
        rep = lambda x: np.broadcast_to(x[None], (B, len(x)))
        e = Ensayos(d["cand"], d["tasas"][cs], d["estimulada"][cs], rep(modo), rep(a), rep(b), rep(c))
        cuenta = mot.correr(e, pasos(t_ms), semilla * 1000 + j).cpu().numpy()
        for (ci, k), x in zip(tr, cuenta):
            out[ci, k] = x
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def guardar(ruta, cuentas, idx, **meta):
    fuera_mask = np.ones(cuentas.shape[2], bool)
    fuera_mask[idx] = False
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, idx=idx.astype(np.int32), cuentas=cuentas[:, :, idx].astype(np.uint16),
                        fuera=cuentas[:, :, fuera_mask].sum(2).astype(np.int64),
                        **{k: np.array(v) for k, v in meta.items()})


def motor():
    import correr_gpu as cg
    return cg.motor()


def cmd_originales():
    d = entradas()
    mot = motor()
    for modo_mosca in MODOS_A_CORRER:
        for k in range(N_REPLICAS + 1):
            etq = "referencia" if k == 0 else f"original_s{k}"
            ruta = DIR_F3 / "moscas" / modo_mosca / f"{etq}.npz"
            if ruta.exists():
                continue
            s = semilla_original(k, modo_mosca)
            cu, seg = correr_mosca(mot, d, config(d, None), modo_mosca, s)
            idx = np.union1d(np.flatnonzero(cu.sum((0, 1)) > 0), d["idx_salidas"])
            guardar(ruta, cu, idx, modo_mosca=modo_mosca, semilla=s, segundos=seg, reemplazada=-1,
                    **MODOS[modo_mosca])
            print(f"{modo_mosca}/{etq}: {seg:.0f} s, {len(idx)} neuronas guardadas", flush=True)


def cmd_piloto():
    d = entradas()
    idx = np.load(DIR_F3 / "activas_ref.npy")
    p = pd.read_csv(os.environ.get("FASE3_PILOTO", DIR_F3 / "piloto.csv"))
    mot = motor()
    for modo_mosca in MODOS_A_CORRER:
        for i in p.indice:
            etq = f"n{int(i)}"
            ruta = DIR_F3 / "moscas" / modo_mosca / f"{etq}.npz"
            if ruta.exists():
                continue
            s = semilla_neurona(i, modo_mosca)
            cu, seg = correr_mosca(mot, d, config(d, int(i)), modo_mosca, s)
            guardar(ruta, cu, np.union1d(idx, [int(i)]), modo_mosca=modo_mosca, semilla=s, segundos=seg, reemplazada=int(i),
                    **MODOS[modo_mosca])
            print(f"{modo_mosca}/{etq}: {seg:.0f} s", flush=True)


def cmd_nulas():
    d = entradas()
    idx = np.load(DIR_F3 / "activas_ref.npy")
    mot = motor()
    for k in range(1001, 1001 + N_NULAS):
        ruta = DIR_F3 / "moscas" / "completo" / f"nula_{k}.npz"
        if ruta.exists():
            continue
        s = semilla_original(k, "completo")
        cu, seg = correr_mosca(mot, d, config(d, None), "completo", s)
        guardar(ruta, cu, idx, modo_mosca="completo", semilla=s, segundos=seg, reemplazada=-1,
                **MODOS["completo"])
        print(f"completo/nula_{k}: {seg:.0f} s", flush=True)


def semilla_extra(indice, j):
    """Semillas nuevas (j = 1, 2) para repetir una neurona; iguales con los dos ajustes de copia."""
    return SEMILLA + 3_000_000 + 2 * int(indice) + 300_000 * int(j)


def _correr_neurona(mot, d, idx, i, etq, s, fuente):
    ruta = DIR_F3 / "moscas" / "completo" / f"{etq}.npz"
    if ruta.exists():
        return
    cu, seg = correr_mosca(mot, d, config(d, int(i)), "completo", s)
    guardar(ruta, cu, np.union1d(idx, [int(i)]), modo_mosca="completo", semilla=s, segundos=seg,
            reemplazada=int(i), fuente_copias=fuente, **MODOS["completo"])
    print(f"completo/{etq}: {seg:.0f} s", flush=True)


def cmd_control():
    """Las presinápticas de MN9 del piloto con las copias de la Fase 2 (copias_fase2.npz), misma semilla."""
    d = entradas("copias_fase2.npz")
    idx = np.load(DIR_F3 / "activas_ref.npy")
    p = pd.read_csv(DIR_F3 / "piloto.csv")
    mot = motor()
    for i in p[p.grupo.str.startswith("mn9")].indice:
        _correr_neurona(mot, d, idx, i, f"n{int(i)}_f2", semilla_neurona(i, "completo"), "fase2")


def cmd_extra():
    """Repeticiones con semillas nuevas de extra.csv (indice, fuente = reajuste | fase2, j)."""
    idx = np.load(DIR_F3 / "activas_ref.npy")
    ex = pd.read_csv(DIR_F3 / "extra.csv")
    mot = motor()
    ds = {"reajuste": entradas(), "fase2": entradas("copias_fase2.npz")}
    for r in ex.itertuples():
        suf = "" if r.fuente == "reajuste" else "_f2"
        _correr_neurona(mot, ds[r.fuente], idx, r.indice, f"n{int(r.indice)}{suf}_s{int(r.j)}",
                        semilla_extra(r.indice, r.j), r.fuente)


def cmd_relleno():
    """Nulas de relleno para el recorte (k = 2001 ..), separadas de las de falsas alarmas."""
    d = entradas()
    idx = np.load(DIR_F3 / "activas_ref.npy")
    mot = motor()
    for k in range(2001, 2001 + int(os.environ.get("FASE3_N_RELLENO", 20))):
        ruta = DIR_F3 / "moscas" / "completo" / f"relleno_{k}.npz"
        if ruta.exists():
            continue
        s = semilla_original(k, "completo")
        cu, seg = correr_mosca(mot, d, config(d, None), "completo", s)
        guardar(ruta, cu, idx, modo_mosca="completo", semilla=s, segundos=seg, reemplazada=-1,
                **MODOS["completo"])
        print(f"completo/relleno_{k}: {seg:.0f} s", flush=True)


if __name__ == "__main__":
    {"originales": cmd_originales, "piloto": cmd_piloto, "nulas": cmd_nulas, "control": cmd_control,
     "extra": cmd_extra, "relleno": cmd_relleno}[sys.argv[1]]()
