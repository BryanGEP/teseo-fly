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
SEMILLAS_RUIDO = (20, 21)          # registros de la original con otras semillas (fase2_techo_ruido.py)
BINS_TASA = ((0, 1, "< 1 Hz"), (1, 5, "1–5 Hz"), (5, np.inf, "> 5 Hz"))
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
    # Techo de ruido: la original con otras semillas frente al mismo registro de referencia.
    rr = {k: DIR_SAL / "registros" / f"original_s{k}.npz" for k in SEMILLAS_RUIDO}
    if all(r.exists() for r in rr.values()):
        Rk = {k: np.load(r)["R"] for k, r in rr.items()}
        for k in SEMILLAS_RUIDO:
            df[f"r2_ruido_s{k}"] = r2_en_red(R0, Rk[k], act)
        a, b = SEMILLAS_RUIDO
        df[f"r2_ruido_s{a}_s{b}"] = r2_en_red(Rk[a], Rk[b], act)
        df["r2_ruido"] = df[[f"r2_ruido_s{k}" for k in SEMILLAS_RUIDO]].mean(1)
    # Copia (c) aislada funcionando: entrada original y disparo al azar (fase2_copia_aislada.py).
    ca = DIR_SAL / "copia_aislada" / "comparacion.csv"
    if ca.exists():
        c = pd.read_csv(ca).set_index("indice")
        df["r2_aislado_azar"] = df.indice.map(c.r2_aislado_azar)
        df["sesgo_aislado_hz"] = df.indice.map(c.sesgo_aislado_hz)
    return df


PISO, TECHO = 1e-3, 10.0          # error 1 − R² dibujado en [PISO, TECHO] (log)
DESPLAZ = {122180: (-95, 22), 4346: (6, -48), 60755: (40, -30)}   # etiquetas sin encimarse (puntos)


def paneles(df):
    out = []
    if "r2_aislado_azar" in df:
        out.append(("r2_aislado_azar", "(c) aislada funcionando: entrada original,\ndisparo al azar, sin red",
                    "aislada con azar"))
    out += [(f"r2_red_{n}", t, "en la red") for n, t in NIVELES.items()]
    if "r2_ruido" in df:
        out.append(("r2_ruido", "techo de ruido: la original con otra semilla\n(media de 2 semillas)",
                    "original vs original"))
    return out


def figura(df: pd.DataFrame):
    pan = paneles(df)
    filas = 2 if len(pan) > 3 else 1
    cols = int(np.ceil(len(pan) / filas))
    fig, axs = plt.subplots(filas, cols, figsize=(6.4 * cols, 6.4 * filas), facecolor="white", sharex=True,
                            sharey=True)
    axs = np.atleast_1d(axs).ravel()
    for ax, (col, titulo, nombre_y) in zip(axs, pan):
        r2r = df[col]
        ok = df.r2_aislado.notna() & r2r.notna()
        ex = np.clip(1 - df.r2_aislado[ok], PISO, TECHO)
        ey = np.clip(1 - r2r[ok], PISO, TECHO)
        d = df[ok].assign(x=ex, y=ey)
        n_techo = int((1 - r2r[ok] > TECHO).sum())
        ax.plot([PISO, TECHO], [PISO, TECHO], color=TINTA2, lw=1, ls="--", zorder=1)
        ax.text(2.2e-3, 1.4e-3, "diagonal: igual error que el ajuste", color=TINTA2, fontsize=8.5,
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
        for _, r in d[(d.critica != "") & (col != "r2_ruido")].iterrows():   # en el ruido se encimarían
            ax.annotate(r.critica, (r.x, r.y), xytext=DESPLAZ[r.indice], textcoords="offset points",
                        fontsize=8.5, color=TINTA, arrowprops=dict(arrowstyle="-", color=TINTA2, lw=0.8))
        med_a, med_r = np.nanmedian(df.r2_aislado[ok]), np.nanmedian(r2r[ok])
        ax.set_title(f"{titulo}\nR² mediano: ajuste {med_a:.2f} · {nombre_y} {med_r:.2f}", loc="left",
                     fontsize=11, color=TINTA)
        ax.text(0.98, 0.02, (f"{n_techo} con error > {TECHO:g} dibujadas arriba · " if n_techo else "")
                + f"error < {PISO:g} dibujado en {PISO:g}", ha="right", fontsize=8, color=TINTA2,
                transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(PISO * 0.8, TECHO * 1.3)
        ax.set_ylim(PISO * 0.8, TECHO * 1.3)
        ax.set_xlabel("error del ajuste, 1 − R² (entrada original, sin azar)", color=TINTA)
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cfcfcf")
        ax.tick_params(colors=TINTA2)
    for ax in axs[::cols]:
        ax.set_ylabel("error frente a la original de referencia, 1 − R²", color=TINTA)
    axs[0].legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.suptitle("Error por neurona activa (1 068) frente a la original de referencia. Abajo a la izquierda = más fiel;\n"
                 "sobre la diagonal = peor que lo que predice el ajuste estático", x=0.01, ha="left", fontsize=12,
                 color=TINTA)
    fig.tight_layout()
    fig.savefig(DIR_SAL / "r2_aislado_vs_red.png", dpi=150, facecolor="white")


def por_tasa(df) -> pd.DataFrame:
    """Medianas por tasa y cuánto del error en la red queda por encima del ruido."""
    filas = []
    for lo, hi, nombre in (*BINS_TASA, (0, np.inf, "todas")):
        s = df[(df.tasa_media_hz >= lo) & (df.tasa_media_hz < hi)]
        f = {"tasa": nombre, "n": len(s), "r2_aislado": s.r2_aislado.median()}
        if "r2_aislado_azar" in s:
            f["r2_aislado_azar"] = s.r2_aislado_azar.median()
        if "r2_ruido" in s:
            f["r2_ruido"] = s.r2_ruido.median()
            f["r2_ruido_entre_semillas_nuevas"] = s[f"r2_ruido_s{SEMILLAS_RUIDO[0]}_s{SEMILLAS_RUIDO[1]}"].median()
        for n in NIVELES:
            c = f"r2_red_{n}"
            f[f"r2_red_{n}"] = s[c].median()
            if "r2_ruido" in s:
                e_red, e_ruido = 1 - s[c], 1 - s.r2_ruido
                # parte del error mediano en la red que queda por encima del ruido
                f[f"exceso_sobre_ruido_{n}"] = 1 - e_ruido.median() / e_red.median()
                # neuronas cuyo error en la red supera el de las dos corridas originales
                peor = np.maximum(*(1 - s[f"r2_ruido_s{k}"] for k in SEMILLAS_RUIDO))
                f[f"frac_sobre_ruido_{n}"] = float((e_red > peor).mean())
        filas.append(f)
    return pd.DataFrame(filas)


def main():
    df = datos()
    df.to_csv(DIR_SAL / "r2_aislado_vs_red.csv", index=False)
    figura(df)
    tab = por_tasa(df)
    tab.to_csv(DIR_SAL / "r2_por_tasa.csv", index=False)
    pd.set_option("display.max_columns", 30)
    print(tab.round(3).to_string(index=False))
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
