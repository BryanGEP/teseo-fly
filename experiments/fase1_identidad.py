"""Fase 1B: calibrar qué significa "la misma mosca".

1. Corre la batería completa sobre R réplicas de la mosca ORIGINAL, cada una
   con una semilla base distinta. Las comparaciones entre réplicas son el
   "ruido de fondo": la línea base de "misma mosca".
2. Prueba de sanidad: corre la batería con las 21 neuronas de azúcar
   silenciadas (100 %) y con la mitad silenciadas (50 %), y verifica que las
   métricas lo detectan.

Pensado para correr con el backend compilado (WSL); con numpy tardaría horas.

    python experiments/fase1_identidad.py                    # 6 réplicas, 20 ensayos de 1 s
    python experiments/fase1_identidad.py --n-replicas 3 --n-run 10   # prueba rápida
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from teseo import DIR_RESULTADOS
from teseo import neuronas as N
from teseo.bateria import BATERIA, ResultadoBateria, correr_bateria, salidas
from teseo.identidad import comparar

SEMILLA = 20261124
DIR_SAL = DIR_RESULTADOS / "fase1"


def obtener(etiqueta, semilla, args, silenciar=()):
    ruta = DIR_SAL / "moscas" / f"{etiqueta}.npz"
    if ruta.exists() and not args.forzar:
        r = ResultadoBateria.cargar(ruta)
        if r.tasas.shape[1] == args.n_run and r.meta.get("t_run_ms") == args.t_run:
            print(f"[caché] {etiqueta}", flush=True)
            return r
    print(f">>> {etiqueta} (semilla {semilla}, {len(silenciar)} silenciadas)", flush=True)
    r = correr_bateria(etiqueta, semilla, n_run=args.n_run, t_run_ms=args.t_run, silenciar=silenciar,
                       n_proc=args.n_proc, backend=args.backend)
    print(f"    {r.meta['total_s']:.0f} s ({r.meta['backend']})", flush=True)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    r.guardar(ruta)
    return r


def figura(replicas, modificadas, df_m, ruta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    azul, naranja, aqua, tinta, tinta2, rejilla = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
    colores_mod = {"sin_azucar_100": naranja, "sin_azucar_50": aqua}
    paneles = [(p, p.lecturas[0]) for p in BATERIA]
    fig = plt.figure(figsize=(16, 8), facecolor="#fcfcfb")
    filas = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.55)
    arriba = filas[0].subgridspec(1, 5, wspace=0.35)
    abajo = filas[1].subgridspec(1, 3, wspace=0.3)

    for i, (p, lec) in enumerate(paneles):
        ax = fig.add_subplot(arriba[0, i])
        c0 = replicas[0].curva(p, lec)
        # banda: rango entre réplicas de la media
        medias = np.array([r.curva(p, lec).media.values for r in replicas])
        ax.fill_between(c0.freq, medias.min(0), medias.max(0), color=azul, alpha=0.2, lw=0)
        ax.plot(c0.freq, medias.mean(0), color=azul, lw=2, marker="o", ms=4, label=f"original ({len(replicas)} semillas)")
        for etq, r in modificadas.items():
            c = r.curva(p, lec)
            ax.plot(c.freq, c.media, color=colores_mod[etq], lw=2, marker="o", ms=4,
                    label=etq.replace("sin_azucar_", "sin azúcar ") + " %")
        ax.set_title(f"{p.nombre} → {lec}", loc="left", fontsize=10, color=tinta)
        ax.set_xlabel("Hz del estímulo" + (" (azúcar fijo 100 Hz)" if p.fijo else ""), fontsize=8)
        if i == 0:
            ax.set_ylabel("Tasa [Hz]")
            ax.legend(frameon=False, fontsize=7, loc="upper left")
        ax.set_ylim(bottom=0)

    metricas = [("pearson", "A  Correlación de Pearson", "más alto = más parecida"),
                ("distancia_z", "B  Distancia normalizada (rms z)", "~1 = misma mosca"),
                ("clasificador", "C  Precisión del clasificador", "~0,5 = indistinguibles")]
    grupos = ["línea base", "sin_azucar_50", "sin_azucar_100"]
    for i, (m, titulo, nota) in enumerate(metricas):
        ax = fig.add_subplot(abajo[0, i])
        for g_i, g in enumerate(grupos):
            v = df_m[df_m.grupo == g][m].values
            color = azul if g == "línea base" else colores_mod[g]
            x = g_i + np.random.default_rng(0).uniform(-0.12, 0.12, len(v))
            ax.scatter(x, v, s=22, color=color, alpha=0.8, edgecolors="#fcfcfb", linewidths=0.8, zorder=3)
            ax.hlines(np.median(v), g_i - 0.25, g_i + 0.25, color=tinta, lw=1.5, zorder=4)
        ax.set_xticks(range(len(grupos)), ["original\nvs original", "sin azúcar\n50 %", "sin azúcar\n100 %"], fontsize=8)
        ax.set_title(titulo, loc="left", fontsize=10, color=tinta, pad=16)
        ax.text(0, 1.015, nota, transform=ax.transAxes, fontsize=8, color=tinta2, va="bottom")
        if m == "distancia_z":
            ax.set_yscale("log")
            ax.axhline(1, color=tinta2, lw=0.8, ls="--")
        if m == "clasificador":
            ax.axhline(0.5, color=tinta2, lw=0.8, ls="--")
            ax.set_ylim(0.3, 1.02)

    for ax in fig.axes:
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=rejilla, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Fase 1 · Batería de referencia (fila superior) y métricas de identidad (fila inferior)",
                 x=0.01, ha="left", fontsize=12, color=tinta)
    fig.savefig(ruta, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-replicas", type=int, default=6)
    ap.add_argument("--n-run", type=int, default=20)
    ap.add_argument("--t-run", type=float, default=1000)
    ap.add_argument("--n-proc", type=int, default=0)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--forzar", action="store_true", help="ignorar la caché de moscas")
    args = ap.parse_args()
    DIR_SAL.mkdir(parents=True, exist_ok=True)

    sal = salidas()
    sal.to_csv(DIR_SAL / "salidas.csv", index=False)
    print(f"Salidas medidas: {len(sal)} ({sal.clase.value_counts().to_dict()})", flush=True)

    replicas = [obtener(f"original_s{k}", SEMILLA + 1000 * k, args) for k in range(args.n_replicas)]
    rng = np.random.default_rng(SEMILLA)
    mitad = sorted(rng.choice(N.AZUCAR_DER, size=len(N.AZUCAR_DER) // 2, replace=False).tolist())
    modificadas = {
        "sin_azucar_50": obtener("sin_azucar_50", SEMILLA + 500_000, args, silenciar=mitad),
        "sin_azucar_100": obtener("sin_azucar_100", SEMILLA + 900_000, args, silenciar=N.AZUCAR_DER),
    }

    filas = []
    for i, j in itertools.combinations(range(len(replicas)), 2):
        filas.append({"grupo": "línea base", "a": replicas[i].etiqueta, "b": replicas[j].etiqueta, **comparar(replicas[i], replicas[j])})
    for etq, mod in modificadas.items():
        for r in replicas:
            filas.append({"grupo": etq, "a": r.etiqueta, "b": etq, **comparar(r, mod)})
    df_m = pd.DataFrame(filas)
    df_m.to_csv(DIR_SAL / "metricas.csv", index=False)

    resumen = {}
    for g, d in df_m.groupby("grupo", sort=False):
        resumen[g] = {m: {"mediana": float(d[m].median()), "min": float(d[m].min()), "max": float(d[m].max())}
                      for m in ("pearson", "distancia_z", "clasificador")}
        resumen[g]["n_comparaciones"] = int(len(d))
    # Separación: ¿todas las comparaciones modificadas caen fuera del rango de la línea base?
    base = df_m[df_m.grupo == "línea base"]
    for etq in modificadas:
        d = df_m[df_m.grupo == etq]
        resumen[etq]["detectado"] = {
            "pearson": bool(d.pearson.max() < base.pearson.min()),
            "distancia_z": bool(d.distancia_z.min() > base.distancia_z.max()),
            "clasificador": bool(d.clasificador.min() > base.clasificador.max()),
        }

    curvas = pd.concat([r.curva(p, lec).assign(mosca=r.etiqueta) for r in [*replicas, *modificadas.values()]
                        for p in BATERIA for lec in p.lecturas], ignore_index=True)
    curvas.to_csv(DIR_SAL / "curvas_dosis_respuesta.csv", index=False)

    meta = {"semilla": SEMILLA, "n_replicas": args.n_replicas, "n_run": args.n_run, "t_run_ms": args.t_run,
            "n_condiciones": len(replicas[0].condiciones), "n_salidas": int(len(sal)),
            "silenciadas_50": [int(x) for x in mitad],
            "tiempo_simulacion_total_s": round(sum(r.meta.get("total_s", 0) for r in [*replicas, *modificadas.values()]), 1),
            "tiempos_moscas_s": {r.etiqueta: r.meta.get("total_s") for r in [*replicas, *modificadas.values()]},
            "backend": replicas[0].meta.get("backend"), "resumen": resumen}
    (DIR_SAL / "resumen.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    figura(replicas, modificadas, df_m, DIR_SAL / "identidad.png")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
