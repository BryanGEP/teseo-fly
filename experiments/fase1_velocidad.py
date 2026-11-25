"""Fase 1A: velocidad y equivalencia de backends (numpy-Windows vs. C++ compilado en WSL).

Paso 1, en cada entorno (mide tiempos y guarda las tasas de MN9 por ensayo):
    # Windows (numpy)
    .venv/Scripts/python experiments/fase1_velocidad.py medir --backend numpy --etiqueta numpy_windows
    # WSL (C++ standalone)
    python experiments/fase1_velocidad.py medir --backend standalone --etiqueta standalone_wsl

Paso 2, en cualquiera de los dos (compara y hace la figura):
    python experiments/fase1_velocidad.py comparar numpy_windows standalone_wsl

`medir` hace:
  a) 3 ensayos aislados de 1 s (azúcar a 150 Hz), 1 proceso; se reporta la mediana.
  b) el barrido rápido: 10–200 Hz, 10 ensayos de 250 ms por frecuencia, en paralelo.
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

import numpy as np
import pandas as pd
from brian2 import Hz, ms

from teseo import DIR_RESULTADOS
from teseo import neuronas as N
from teseo.simulacion import Experimento, correr_experimentos, parametros_shiu

SEMILLA = 20261124
DIR_SAL = DIR_RESULTADOS / "fase1" / "velocidad"
FREQS = list(range(10, 201, 10))


def tasas_por_ensayo(df_spk, nid, nombres, n_run, t_s):
    filas = []
    for e in nombres:
        c = df_spk[(df_spk.exp_name == e) & (df_spk.flywire_id == nid)].groupby("trial").size()
        for k in range(n_run):
            filas.append({"exp_name": e, "trial": k, "tasa_hz": c.get(k, 0) / t_s})
    return pd.DataFrame(filas)


def medir(args):
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    out = {"etiqueta": args.etiqueta, "plataforma": platform.platform(), "python": platform.python_version()}

    # a) ensayo aislado de 1 s, 1 proceso
    t_aislado = []
    for rep in range(3):
        e = Experimento(f"aislado_{rep}", N.AZUCAR_DER, parametros_shiu(r_poi=150 * Hz, t_run=1000 * ms, n_run=1))
        t0 = time.perf_counter()
        df, pared, backend = correr_experimentos([e], semilla_base=SEMILLA, n_proc=1, backend=args.backend, verbose=0)
        t_aislado.append({"pared_total_s": time.perf_counter() - t0, "pared_ensayo_s": pared})
        print(f"ensayo aislado {rep}: {t_aislado[-1]['pared_total_s']:.1f} s total, {pared:.1f} s simulando", flush=True)
    out["backend"] = backend
    out["ensayo_1s"] = t_aislado

    # b) barrido rápido
    exps = [Experimento(f"azucarR_{f}Hz", N.AZUCAR_DER, parametros_shiu(r_poi=f * Hz, t_run=250 * ms, n_run=10)) for f in FREQS]
    t0 = time.perf_counter()
    df, pared, _ = correr_experimentos(exps, semilla_base=SEMILLA, n_proc=args.n_proc, backend=args.backend)
    out["barrido_rapido"] = {"pared_total_s": time.perf_counter() - t0, "pared_sim_s": pared, "n_ensayos": len(exps) * 10,
                             "n_proc": args.n_proc or "auto"}
    print(f"barrido rápido: {out['barrido_rapido']['pared_total_s']:.0f} s", flush=True)
    tasas_por_ensayo(df, N.MN9, [e.nombre for e in exps], 10, 0.25).to_csv(DIR_SAL / f"{args.etiqueta}_rapido_mn9.csv", index=False)

    # c) opcional: protocolo completo (1 s × 30) para comparar con la Fase 0
    if args.completo_desde_fase0:
        # La Fase 0 corrió exactamente este protocolo con numpy y la misma semilla:
        # se reutilizan sus spikes en vez de repetir ~48 min de cómputo.
        meta = json.loads((DIR_RESULTADOS / "fase0" / "metadatos.json").read_text(encoding="utf-8"))
        assert meta["semilla"] == SEMILLA and meta["t_run_ms"] == 1000 and meta["n_run"] == 30
        df = pd.read_parquet(DIR_RESULTADOS / "fase0" / "azucar_mn9_spikes.parquet")
        out["barrido_completo"] = {"pared_sim_s": meta["tiempo_pared_s"], "n_ensayos": 600, "n_proc": meta["n_proc"],
                                   "fuente": "results/fase0 (reutilizado)"}
        tasas_por_ensayo(df, N.MN9, [f"azucarR_{f}Hz" for f in FREQS], 30, 1.0).to_csv(DIR_SAL / f"{args.etiqueta}_completo_mn9.csv", index=False)
    elif args.completo:
        exps = [Experimento(f"azucarR_{f}Hz", N.AZUCAR_DER, parametros_shiu(r_poi=f * Hz, t_run=1000 * ms, n_run=30)) for f in FREQS]
        t0 = time.perf_counter()
        df, pared, _ = correr_experimentos(exps, semilla_base=SEMILLA, n_proc=args.n_proc, backend=args.backend)
        out["barrido_completo"] = {"pared_total_s": time.perf_counter() - t0, "pared_sim_s": pared, "n_ensayos": len(exps) * 30}
        print(f"barrido completo: {out['barrido_completo']['pared_total_s']:.0f} s", flush=True)
        tasas_por_ensayo(df, N.MN9, [e.nombre for e in exps], 30, 1.0).to_csv(DIR_SAL / f"{args.etiqueta}_completo_mn9.csv", index=False)

    (DIR_SAL / f"{args.etiqueta}_tiempos.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- estadística
def perm_test(a, b, n=20000, rng=None):
    """p-valor bilateral de diferencia de medias por permutación."""
    rng = rng or np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    x = np.concatenate([a, b])
    cuenta = 0
    for _ in range(n):
        rng.shuffle(x)
        cuenta += abs(x[: len(a)].mean() - x[len(a):].mean()) >= obs - 1e-12
    return (cuenta + 1) / (n + 1)


def comparar_tablas(ta: pd.DataFrame, tb: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for e in ta.exp_name.unique():
        a = ta[ta.exp_name == e].tasa_hz.values
        b = tb[tb.exp_name == e].tasa_hz.values
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 else np.nan
        filas.append({"freq": int(e.split("_")[1][:-2]), "media_a": a.mean(), "media_b": b.mean(),
                      "de_a": a.std(ddof=1), "de_b": b.std(ddof=1), "dif": b.mean() - a.mean(),
                      "d_cohen": (b.mean() - a.mean()) / sd if sd > 0 else 0.0,
                      "p_perm": perm_test(a, b, rng=rng) if sd > 0 else 1.0})
    df = pd.DataFrame(filas).sort_values("freq")
    # Holm-Bonferroni
    orden = np.argsort(df.p_perm.values)
    m = len(df)
    p_holm = np.empty(m)
    acum = 0
    for k, i in enumerate(orden):
        acum = max(acum, min(1, (m - k) * df.p_perm.values[i]))
        p_holm[i] = acum
    df["p_holm"] = p_holm
    return df


def comparar(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ta_, tb_ = args.etiquetas
    res = {}
    for modo in ("rapido", "completo"):
        fa, fb = DIR_SAL / f"{ta_}_{modo}_mn9.csv", DIR_SAL / f"{tb_}_{modo}_mn9.csv"
        if not (fa.exists() and fb.exists()):
            continue
        df = comparar_tablas(pd.read_csv(fa), pd.read_csv(fb))
        df.to_csv(DIR_SAL / f"comparacion_{modo}.csv", index=False)
        res[modo] = df
        print(f"\n=== {modo}: {ta_} (a) vs {tb_} (b) ===")
        print(df.round(3).to_string(index=False))

    tiempos = {e: json.loads((DIR_SAL / f"{e}_tiempos.json").read_text(encoding="utf-8")) for e in args.etiquetas}

    azul, naranja, tinta2, rejilla = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
    paneles = [m for m in ("completo", "rapido") if m in res]
    fig, axs = plt.subplots(1, len(paneles) + 1, figsize=(5 * (len(paneles) + 1), 4), facecolor="#fcfcfb")
    for ax, modo in zip(axs, paneles):
        df = res[modo]
        for col, de, color, nombre in [("media_a", "de_a", azul, ta_), ("media_b", "de_b", naranja, tb_)]:
            ax.errorbar(df.freq + (-1.5 if color == azul else 1.5), df[col], yerr=df[de], color=color, lw=2,
                        marker="o", ms=4, capsize=0, label=nombre.replace("_", " "))
        ax.set_title(f"MN9, barrido {'1 s × 30' if modo == 'completo' else '250 ms × 10'}", loc="left")
        ax.set_xlabel("Frecuencia de las neuronas de azúcar [Hz]")
        ax.set_ylabel("Tasa de MN9 [Hz] (media ± DE)")
        ax.legend(frameon=False, loc="upper left")
    ax = axs[-1]
    etiquetas = [e.replace("_", "\n") for e in args.etiquetas]
    val = [np.median([x["pared_ensayo_s"] for x in tiempos[e]["ensayo_1s"]]) for e in args.etiquetas]
    barras = ax.bar(etiquetas, val, color=[azul, naranja], width=0.5)
    for b_, v in zip(barras, val):
        ax.annotate(f"{v:.1f} s", (b_.get_x() + b_.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center")
    ax.set_title("Tiempo de un ensayo de 1 s (1 proceso)", loc="left")
    ax.set_ylabel("Segundos de pared")
    for a in axs:
        a.set_facecolor("#fcfcfb")
        a.grid(axis="y", color=rejilla, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(DIR_SAL / "velocidad_equivalencia.png", dpi=200, facecolor=fig.get_facecolor())

    resumen = {"tiempos": tiempos}
    for modo, df in res.items():
        resumen[f"equivalencia_{modo}"] = {
            "min_p_holm": float(df.p_holm.min()), "max_abs_d_cohen": float(df.d_cohen.abs().max()),
            "max_abs_dif_hz": float(df.dif.abs().max()), "n_frecuencias": int(len(df)),
            "corr_medias": float(np.corrcoef(df.media_a, df.media_b)[0, 1]),
        }
    (DIR_SAL / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k != "tiempos"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("medir")
    m.add_argument("--backend", required=True, choices=["numpy", "cython", "standalone"])
    m.add_argument("--etiqueta", required=True)
    m.add_argument("--n-proc", type=int, default=0)
    m.add_argument("--completo", action="store_true", help="correr también 1 s × 30 (Fase 0)")
    m.add_argument("--completo-desde-fase0", action="store_true", help="tomar el 1 s × 30 de results/fase0 (solo numpy)")
    c = sub.add_parser("comparar")
    c.add_argument("etiquetas", nargs=2)
    args = ap.parse_args()
    medir(args) if args.cmd == "medir" else comparar(args)


if __name__ == "__main__":
    main()
