"""Fase 0: reproducir la respuesta de MN9 a la activación de neuronas de azúcar.

Replica el barrido de frecuencias de la Fig. 1 de Shiu et al. (2024, Nature):
se activan con entrada Poisson las 21 neuronas gustativas de azúcar del lado
derecho a 10, 20, ..., 200 Hz y se mide la tasa de disparo de la motoneurona
MN9 (extensión de la probóscide). Parámetros del modelo: los de Shiu, sin cambios.

Uso:
    python experiments/fase0_azucar_mn9.py                 # protocolo del paper (1 s x 30 ensayos)
    python experiments/fase0_azucar_mn9.py --t-run 250 --n-run 10   # versión rápida
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brian2 import Hz, ms

from teseo import DIR_RESULTADOS
from teseo import neuronas as N
from teseo.simulacion import Experimento, correr_experimentos, parametros_shiu, tasas

SEMILLA = 20261124


def figura(df_t: pd.DataFrame, activas: pd.Series, freqs, meta: dict, ruta: Path) -> None:
    azul, naranja, gris = "#2a78d6", "#eb6834", "#52514e"
    tinta, tinta2, rejilla = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": tinta2, "axes.labelcolor": tinta,
                         "xtick.color": tinta2, "ytick.color": tinta2, "font.family": "DejaVu Sans"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), facecolor="#fcfcfb",
                               gridspec_kw={"width_ratios": [1.4, 1]})
    for ax in (a, b):
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=rejilla, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    for nid, color, nombre in [(N.MN9, azul, "MN9 (Fig. 1)"), (N.MN9_CONTRALATERAL, naranja, "MN9 contralateral")]:
        d = df_t[df_t.flywire_id == nid].set_index("freq").loc[freqs]
        a.fill_between(freqs, d.tasa_hz - d.std_hz, d.tasa_hz + d.std_hz, color=color, alpha=0.15, lw=0)
        a.plot(freqs, d.tasa_hz, color=color, lw=2, marker="o", ms=4, label=nombre)
        a.annotate(f"{d.tasa_hz.iloc[-1]:.0f} Hz", (freqs[-1], d.tasa_hz.iloc[-1]),
                   xytext=(6, 0), textcoords="offset points", va="center", color=tinta, fontsize=9)
    a.set_xlabel("Frecuencia de las neuronas de azúcar [Hz]")
    a.set_ylabel("Tasa de disparo de MN9 [Hz]")
    a.set_title("A  Respuesta de MN9 (media ± DE entre ensayos)", loc="left", color=tinta, fontsize=11)
    a.legend(frameon=False, loc="upper left")
    a.set_xlim(0, freqs[-1] * 1.08)
    a.set_ylim(bottom=0)

    b.plot(freqs, activas.loc[freqs].values, color=gris, lw=2, marker="o", ms=4)
    b.set_xlabel("Frecuencia de las neuronas de azúcar [Hz]")
    b.set_ylabel("Neuronas activas (tasa media ≥ 1 Hz)")
    b.set_title("B  Tamaño de la respuesta cerebral", loc="left", color=tinta, fontsize=11)
    b.set_xlim(0, freqs[-1] * 1.08)
    b.set_ylim(bottom=0)

    fig.text(0.01, 0.01,
             f"Modelo LIF de Shiu et al. 2024 · FlyWire v630 · {meta['n_neuronas']:,} neuronas · "
             f"{meta['t_run_ms']:.0f} ms × {meta['n_run']} ensayos por punto · semilla {meta['semilla']}",
             fontsize=8, color=tinta2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ruta, dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(ruta.with_suffix(".pdf"), facecolor=fig.get_facecolor())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t-run", type=float, default=1000, help="duración de cada ensayo [ms] (paper: 1000)")
    ap.add_argument("--n-run", type=int, default=30, help="ensayos por frecuencia (paper: 30)")
    ap.add_argument("--freqs", type=int, nargs="+", default=list(range(10, 201, 10)))
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    ap.add_argument("--n-proc", type=int, default=0, help="procesos en paralelo (0 = automático)")
    ap.add_argument("--backend", default="auto", choices=["auto", "standalone", "numpy", "cython"])
    ap.add_argument("--salida", type=Path, default=DIR_RESULTADOS / "fase0")
    args = ap.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    exps = [Experimento(f"azucarR_{f}Hz", N.AZUCAR_DER, parametros_shiu(r_poi=f * Hz, t_run=args.t_run * ms, n_run=args.n_run))
            for f in args.freqs]
    print(f">>> {len(exps)} frecuencias × {args.n_run} ensayos de {args.t_run:.0f} ms", flush=True)

    df_spk, pared, backend = correr_experimentos(exps, semilla_base=args.semilla, n_proc=args.n_proc, backend=args.backend)
    print(f">>> Tiempo de pared: {pared:.0f} s (backend {backend})", flush=True)
    df_spk.to_parquet(args.salida / "azucar_mn9_spikes.parquet", compression="brotli")

    t_s = args.t_run / 1000
    df_t = tasas(df_spk, [N.MN9, N.MN9_CONTRALATERAL], t_s, args.n_run)
    df_t.insert(0, "freq", df_t.exp_name.str.extract(r"_(\d+)Hz")[0].astype(int))
    df_t.to_csv(args.salida / "azucar_mn9_tasas.csv", index=False)

    cuentas = df_spk.groupby(["exp_name", "flywire_id"]).size() / (t_s * args.n_run)
    activas = (cuentas >= 1).groupby(level=0).sum()
    activas.index = activas.index.str.extract(r"_(\d+)Hz")[0].astype(int).values

    from teseo.simulacion import RUTA_COMP_630

    n_neuronas = len(pd.read_csv(RUTA_COMP_630, index_col=0))
    import brian2
    meta = {
        "experimento": "fase0_azucar_mn9", "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "semilla": args.semilla, "t_run_ms": args.t_run, "n_run": args.n_run, "freqs_hz": args.freqs,
        "n_neuronas": n_neuronas, "n_proc": args.n_proc or "auto", "tiempo_pared_s": round(pared, 1),
        "seg_pared_por_ensayo": round(pared / (len(exps) * args.n_run), 2),
        "backend_brian2": backend, "brian2": brian2.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "python": platform.python_version(), "so": platform.platform(), "cpu": platform.processor(),
        "n_cpu_logicas": os.cpu_count(), "spikes_totales": int(len(df_spk)),
        "neuronas_activas_por_freq": {int(k): int(v) for k, v in activas.items()},
    }
    (args.salida / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    figura(df_t, activas, args.freqs, meta, args.salida / "azucar_mn9.png")
    print(df_t[df_t.flywire_id == N.MN9][["freq", "tasa_hz", "std_hz"]].to_string(index=False))
    print(f">>> Figura: {args.salida / 'azucar_mn9.png'}")


if __name__ == "__main__":
    main()
