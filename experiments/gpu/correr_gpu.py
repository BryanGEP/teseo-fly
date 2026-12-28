"""Corre el motor de prueba en GPU (venv de GPU: /root/teseo-fly/.venv-gpu).

Subcomandos:
  validar   corre la batería completa (32 condiciones × 20 ensayos de 1 s) de
            cada mosca de results/gpu/entradas/ y guarda results/gpu/moscas/<etq>.npz.
            La original se corre con 3 semillas (original_gpu_s0..s2).
  banco     velocidad y memoria con lotes de 1, 8, 32, 128 (y más) ensayos:
            results/gpu/banco.csv

Uso (en WSL): /root/teseo-fly/.venv-gpu/bin/python experiments/gpu/correr_gpu.py validar
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from motor_gpu import Ensayos, MotorGPU, pasos

DIR_GPU = RAIZ / "results" / "gpu"
DIR_DATOS = Path(os.environ.get("TESEO_DATOS", RAIZ / "data"))
RUTA_CON = DIR_DATOS / "2023_03_23_connectivity_630_final.parquet"
SEMILLA = 20261124


def motor(compilar=True) -> MotorGPU:
    c = pd.read_parquet(RUTA_CON, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    n = int(np.load(next((DIR_GPU / "entradas").glob("*.npz")))["n"])
    return MotorGPU(c.Presynaptic_Index.values.astype(np.int64), c.Postsynaptic_Index.values.astype(np.int64),
                    c["Excitatory x Connectivity"].values.astype(np.float32), n, compilar=compilar)


def cargar(etq):
    return dict(np.load(DIR_GPU / "entradas" / f"{etq}.npz"))


def lote(d, ensayos):
    """Ensayos (lista de índices de condición) de una misma mosca → Ensayos."""
    B = len(ensayos)
    rep = lambda x: np.repeat(x[None], B, 0)
    return Ensayos(d["cand"], d["tasas"][ensayos], d["estimulada"][ensayos], rep(d["modo"]), rep(d["a"]),
                   rep(d["b"]), rep(d["c"]))


def correr_mosca(mot: MotorGPU, d, semilla: int, B: int):
    """Batería completa de una mosca en lotes de B ensayos. Devuelve tasas (C, n_run, J), R (C, N), segundos."""
    C, n_run = len(d["condiciones"]), int(d["n_run"])
    n_pasos = pasos(float(d["t_run_ms"]))
    t_s = float(d["t_run_ms"]) / 1000
    trabajos = [(c, k) for c in range(C) for k in range(n_run)]
    tasas = np.zeros((C, n_run, len(d["idx_salidas"])), np.float32)
    R = np.zeros((C, int(d["n"])), np.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for j in range(0, len(trabajos), B):
        tr = trabajos[j:j + B]
        cuenta = mot.correr(lote(d, [c for c, _ in tr]), n_pasos, semilla * 1000 + j).cpu().numpy()
        for (c, k), x in zip(tr, cuenta):
            tasas[c, k] = x[d["idx_salidas"]] / t_s
            R[c] += x / t_s / n_run
    torch.cuda.synchronize()
    return tasas, R, time.perf_counter() - t0


def cmd_validar(args):
    mot = motor()
    (DIR_GPU / "moscas").mkdir(parents=True, exist_ok=True)
    # calentamiento: compila el núcleo fusionado
    d0 = cargar("original")
    mot.correr(lote(d0, [0] * args.lote), 50, 0)
    plan = [(f"original_gpu_s{k}", "original", SEMILLA + 7000 + k) for k in range(3)]
    plan += [(p.stem, p.stem, SEMILLA + 9000) for p in sorted((DIR_GPU / "entradas").glob("*.npz"))
             if p.stem != "original"]
    for etq, entrada, sem in plan:
        ruta = DIR_GPU / "moscas" / f"{etq}.npz"
        if ruta.exists():
            continue
        d = cargar(entrada)
        tasas, R, seg = correr_mosca(mot, d, sem, args.lote)
        np.savez_compressed(ruta, tasas=tasas, R=R, condiciones=d["condiciones"], salidas=d["salidas"],
                            meta=np.array([json.dumps({"segundos": seg, "lote": args.lote, "semilla": sem})]))
        print(f"{etq}: {seg:.1f} s ({len(d['condiciones']) * int(d['n_run'])} ensayos, lote {args.lote})", flush=True)


def cmd_banco(args):
    mot = motor()
    filas = []
    for etq in ("original", "b_tasa_filtrada_tope_aleatorio_s0_f050p0_c"):
        d = cargar(etq)
        C = len(d["condiciones"])
        for B in args.lotes:
            ens = [i % C for i in range(B)]
            e = lote(d, ens)
            try:
                mot.correr(e, 30, 1)                        # calentamiento / compilación para esta forma
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                mot.correr(e, args.pasos, 2)
                torch.cuda.synchronize()
                seg = time.perf_counter() - t0
            except torch.OutOfMemoryError:
                print(f"{etq} lote {B}: sin memoria", flush=True)
                torch.cuda.empty_cache()
                continue
            mem = torch.cuda.max_memory_allocated() / 2**30
            s_por_ensayo_s = seg / args.pasos * pasos(1000.0) / B   # segundos de pared por ensayo de 1 s
            fila = {"mosca": etq, "lote": B, "pasos": args.pasos, "segundos": round(seg, 2),
                    "ms_por_paso": round(1000 * seg / args.pasos, 3),
                    "s_por_ensayo_de_1s": round(s_por_ensayo_s, 4),
                    "moscas_completas_por_hora": round(3600 / (640 * s_por_ensayo_s), 2),
                    "moscas_rapidas_por_hora": round(3600 / (320 * 0.5 * s_por_ensayo_s), 2),
                    "memoria_gpu_gb": round(mem, 2)}
            filas.append(fila)
            print(fila, flush=True)
            torch.cuda.empty_cache()
    pd.DataFrame(filas).to_csv(DIR_GPU / "banco.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validar")
    p.add_argument("--lote", type=int, default=128)
    p.set_defaults(f=cmd_validar)
    p = sub.add_parser("banco")
    p.add_argument("--lotes", type=int, nargs="+", default=[1, 8, 32, 128, 320, 640])
    p.add_argument("--pasos", type=int, default=2000)
    p.set_defaults(f=cmd_banco)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
