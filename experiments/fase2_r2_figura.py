"""Figura: R² de cada neurona activa aislada (ajuste) frente a su R² dentro de la red.

Solo usa datos ya guardados, sin simular nada:
  * R² "aislado": R² del ajuste estático (ReLU con tope) de la tasa de la
    neurona frente a su entrada, en la mosca original (`modelos.npz`,
    r2_tasa_tope). Mide qué tan bien la copia reproduce la neurona si recibe
    exactamente la entrada que recibía en la red intacta.
  * R² "dentro de la red": tasas por condición de esa neurona con el 100 % de
    las neuronas reemplazadas, frente a la original (registros en modo
    completo, `registros/<nivel>_f100.npz` y `registros/original.npz`).
Marca las 49 presinápticas de MN9 activas en gusto, las 15 que rompen solas y
las críticas de las semillas 0, 1 y 2.

Uso (en WSL, venv de CPU): python experiments/fase2_r2_figura.py
Escribe results/fase2/r2_aislado_vs_red.png y results/fase2/r2_aislado_vs_red.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fase2_tasa import r2_en_red
from fase2_teseo import DIR_SAL
from teseo.reemplazo import ModelosReemplazo, elegibles

NIVELES = {"tasa_filtrada_tope": "(c) tasa filtrada + tope", "tasa_regular": "(d) tasa regular"}
CRITICAS = {122180: "CB4058 (semilla 0)", 4346: "CB0553 (semilla 2)", 60755: "CB0824 (semilla 1)"}
Y_MIN = -1.0                       # R² más bajos se dibujan en el borde (se cuentan en la nota)
GRIS, AZUL, NARANJA = "#b4b4b4", "#257de0", "#f47230"
TINTA, TINTA2 = "#1f1f1f", "#6b6b6b"


def datos() -> pd.DataFrame:
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    e = elegibles()
    act = e[m.activa[e]]
    R0 = np.load(DIR_SAL / "registros" / "original.npz")["R"]
    mn9 = pd.read_csv(DIR_SAL / "critica" / "presinapticas_mn9.csv").set_index("indice")
    df = pd.DataFrame({"indice": act, "r2_aislado": m.r2_tasa_tope[act], "tasa_media_hz": m.r_media[act]})
    for nivel in NIVELES:
        R = np.load(DIR_SAL / "registros" / f"{nivel}_f100.npz")["R"]
        df[f"r2_red_{nivel}"] = r2_en_red(R0, R, act)
    df["presinaptica_mn9"] = df.indice.isin(mn9.index)
    df["rompe_sola"] = df.indice.isin(mn9.index[mn9.rompe.astype(bool)])
    df["distancia_ref_sola"] = df.indice.map(mn9.distancia_ref)
    df["critica"] = df.indice.map(CRITICAS).fillna("")
    return df


PISO, TECHO = 1e-3, 10.0          # error 1 − R² dibujado en [PISO, TECHO] (log)
DESPLAZ = {122180: (-95, 22), 4346: (6, -48), 60755: (40, -30)}   # etiquetas sin encimarse (puntos)


def figura(df: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.4), facecolor="white", sharey=True)
    for ax, (nivel, titulo) in zip(axs, NIVELES.items()):
        r2r = df[f"r2_red_{nivel}"]
        ok = df.r2_aislado.notna() & r2r.notna()
        ex = np.clip(1 - df.r2_aislado[ok], PISO, TECHO)
        ey = np.clip(1 - r2r[ok], PISO, TECHO)
        d = df[ok].assign(x=ex, y=ey)
        n_techo = int((1 - r2r[ok] > TECHO).sum())
        ax.plot([PISO, TECHO], [PISO, TECHO], color=TINTA2, lw=1, ls="--", zorder=1)
        ax.text(2.2e-3, 1.4e-3, "diagonal: igual de fiel en la red que aislada", color=TINTA2, fontsize=8.5,
                rotation=37, rotation_mode="anchor")
        resto = d[~d.presinaptica_mn9]
        ax.scatter(resto.x, resto.y, s=9, color=GRIS, alpha=0.6, lw=0, zorder=2,
                   label=f"otras activas (n = {len(resto)})")
        no_r = d[d.presinaptica_mn9 & ~d.rompe_sola]
        ax.scatter(no_r.x, no_r.y, s=46, marker="o", color=AZUL, edgecolor="white", lw=1.2, zorder=3,
                   label=f"presinápticas de MN9 que no rompen solas (n = {len(no_r)})")
        rom = d[d.rompe_sola]
        ax.scatter(rom.x, rom.y, s=72, marker="^", color=NARANJA, edgecolor="white", lw=1.2, zorder=4,
                   label=f"presinápticas de MN9 que rompen solas (n = {len(rom)})")
        for _, r in d[d.critica != ""].iterrows():
            ax.annotate(r.critica, (r.x, r.y), xytext=DESPLAZ[r.indice], textcoords="offset points",
                        fontsize=8.5, color=TINTA, arrowprops=dict(arrowstyle="-", color=TINTA2, lw=0.8))
        med_a, med_r = np.nanmedian(df.r2_aislado[ok]), np.nanmedian(r2r[ok])
        ax.set_title(f"{titulo}\nR² mediano: aislado {med_a:.2f} · en la red {med_r:.2f}", loc="left",
                     fontsize=11, color=TINTA)
        ax.text(0.98, 0.02, (f"{n_techo} con error > {TECHO:g} dibujadas arriba · " if n_techo else "")
                + f"error < {PISO:g} dibujado en {PISO:g}", ha="right", fontsize=8, color=TINTA2,
                transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(PISO * 0.8, TECHO * 1.3)
        ax.set_ylim(PISO * 0.8, TECHO * 1.3)
        ax.set_xlabel("error aislado, 1 − R² del ajuste (entrada original)", color=TINTA)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cfcfcf")
        ax.tick_params(colors=TINTA2)
    axs[0].set_ylabel("error en la red, 1 − R² (100 % reemplazado frente a la original)", color=TINTA)
    axs[0].legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.suptitle("Copia local frente a red: error por neurona activa (1 068). Abajo a la izquierda = más fiel; "
                 "sobre la diagonal = peor en la red que aislada", x=0.01, ha="left", fontsize=12, color=TINTA)
    fig.tight_layout()
    fig.savefig(DIR_SAL / "r2_aislado_vs_red.png", dpi=150, facecolor="white")


def main():
    df = datos()
    df.to_csv(DIR_SAL / "r2_aislado_vs_red.csv", index=False)
    figura(df)
    pd.set_option("display.width", 250)
    for nivel in NIVELES:
        c = f"r2_red_{nivel}"
        g = df.groupby(np.select([df.rompe_sola, df.presinaptica_mn9], ["rompe", "mn9_no_rompe"], "otras"))
        print(nivel)
        print(g.agg(n=("indice", "size"), aislado=("r2_aislado", "median"), red=(c, "median"),
                    red_frac_menor_0_5=(c, lambda x: float((x < 0.5).mean())),
                    tasa=("tasa_media_hz", "median")).round(3))
        print("  correlación de rangos aislado–red:", round(df.r2_aislado.rank().corr(df[c].rank()), 3),
              "· n con R² aislado nan:", int(df.r2_aislado.isna().sum()), "· n con R² red nan:", int(df[c].isna().sum()))
        print("  tasa vs R² en red (rangos):", round(df.tasa_media_hz.rank().corr(df[c].rank()), 3))
        print("  rompen: distancia_ref sola vs R² en red (rangos):",
              round(df.loc[df.presinaptica_mn9, "distancia_ref_sola"].rank().corr(df.loc[df.presinaptica_mn9, c].rank()), 3))
        print(df[df.critica != ""][["indice", "critica", "r2_aislado", c, "tasa_media_hz"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
