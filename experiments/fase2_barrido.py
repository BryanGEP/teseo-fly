"""Fase 2c: barrido completo de reemplazos sobre las neuronas ACTIVAS.

El piloto mostró que solo 1 068 de las 126 021 neuronas elegibles disparan en
la batería y que todo el cruce del umbral ocurre por debajo del 1 % de las
neuronas totales. Por eso aquí el eje principal es la **fracción de las
neuronas activas** reemplazadas (las inactivas quedan originales), con
fracciones finas al principio.

Diseño
------
  órdenes     aleatorio, hubs_primero, hubs_al_final, por_region (super_class),
              calculados con `reemplazo.orden` y restringidos a las activas
  semillas    0, 1, 2 (semilla del orden y de la simulación)
  niveles     nivel de tasa elegido en la Fase 2c (results/fase2/decision_tasa.json),
              binaria, congelada, silenciada
  extra       la otra variante de tasa, solo en orden aleatorio, semillas SEMILLAS_EXTRA
  fracciones  0,2 · 0,5 · 1 · 2 · 5 · 10 · 20 · 35 · 50 · 75 · 100 % de las activas
              (100 % es la misma mosca para todos los órdenes: se corre una vez por semilla)
  modo        rápido (10 ensayos × 0,5 s) para todo, más una verificación en modo
              completo de orden aleatorio, semilla 0, fracciones ≤ 5 %, niveles principales

Es reanudable: cada mosca queda en caché (results/fase2/moscas/<modo>/b_*.npz) y
se salta si ya existe.

Subcomandos:
    estimar     cuenta las moscas pendientes, mide 2 y estima el tiempo
    correr      corre lo pendiente (rápido y luego la verificación completa)
    analizar    métricas, puntos de Teseo, figuras (results/fase2/barrido/)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from fase2_teseo import DIR_SAL, PRUEBAS, SEMILLA, contra_replicas, cruce, mosca, replicas
from teseo.reemplazo import ModelosReemplazo, _tabla_neuronas, elegibles, orden

DIR_B = DIR_SAL / "barrido"
ORDENES = ("aleatorio", "hubs_primero", "hubs_al_final", "por_region")
SEMILLAS = (0, 1, 2)
FRACCIONES = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)
NIVELES_FIJOS = ("binaria", "congelada", "silenciada")
SEMILLAS_EXTRA = (0, 1, 2)  # (d): al principio solo la 0; las 1 y 2 se agregaron en la Fase 2d
FRAC_VERIFICACION = 0.05
UMBRAL = 1.0


def decision():
    d = json.loads((DIR_SAL / "decision_tasa.json").read_text(encoding="utf-8"))
    return d["nivel_tasa"], d["nivel_extra"]


def semilla_sim(s: int) -> int:
    return SEMILLA + 500_000 + 100_000 * s  # distinta de las del piloto


_ORDENES_CACHE: dict = {}


def activas_en_orden(m: ModelosReemplazo, tipo: str, s: int) -> np.ndarray:
    if (tipo, s) not in _ORDENES_CACHE:
        o = orden(tipo, semilla=s)
        _ORDENES_CACHE[(tipo, s)] = o[m.activa[o]]
    return _ORDENES_CACHE[(tipo, s)]


def configuraciones(m: ModelosReemplazo):
    """Lista de moscas: dict(etiqueta, modo, nivel, orden, semilla, fraccion, semilla_sim, idx)."""
    principal, extra = decision()
    niveles = (*NIVELES_FIJOS, principal)  # los fijos primero: no dependen de la decisión
    out = []

    def agregar(nivel, tipo, s, f, modo="rapido"):
        idx_orden = activas_en_orden(m, tipo, s)
        k = int(round(f * len(idx_orden)))
        etq = (f"b_{nivel}_todas_s{s}" if f == 1.0
               else f"b_{nivel}_{tipo}_s{s}_f{f * 1000:05.1f}".replace(".", "p"))
        if modo == "completo":
            etq += "_c"
        out.append({"etiqueta": etq, "modo": modo, "nivel": nivel, "orden": tipo, "semilla": s, "fraccion": f,
                     "semilla_sim": semilla_sim(s), "idx": idx_orden[:k]})

    for nivel in niveles:
        for s in SEMILLAS:
            for tipo in ORDENES:
                for f in FRACCIONES:
                    agregar(nivel, tipo, s, f)
    for s in SEMILLAS_EXTRA:
        for f in FRACCIONES:
            agregar(extra, "aleatorio", s, f)
    for nivel in niveles:
        for f in FRACCIONES:
            if f <= FRAC_VERIFICACION:
                agregar(nivel, "aleatorio", 0, f, modo="completo")
    return out


def unicas(confs):
    vistas, out = set(), []
    for c in confs:
        if c["etiqueta"] not in vistas:
            vistas.add(c["etiqueta"])
            out.append(c)
    return out


def hecha(c) -> bool:
    return (DIR_SAL / "moscas" / c["modo"] / f"{c['etiqueta']}.npz").exists()


def correr_una(m, c):
    return mosca(c["etiqueta"], c["modo"], c["semilla_sim"], config=m.configurar(c["nivel"], c["idx"]))


# ---------------------------------------------------------------- subcomandos
def cmd_estimar(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    confs = unicas(configuraciones(m))
    pend = [c for c in confs if not hecha(c)]
    principal, _ = decision()
    # Mide 1 mosca rápida y 1 completa del nivel de tasa elegido (las más caras), si están pendientes.
    tiempos = {}
    for modo in ("rapido", "completo"):
        cand = [c for c in pend if c["modo"] == modo and c["nivel"] == principal]
        if cand:
            t0 = time.perf_counter()
            correr_una(m, cand[-1])
            tiempos[modo] = time.perf_counter() - t0
    pend = [c for c in confs if not hecha(c)]
    n = {modo: sum(c["modo"] == modo for c in pend) for modo in ("rapido", "completo")}
    t_r = tiempos.get("rapido", 70.0)
    t_c = tiempos.get("completo", 280.0)
    est_h = (n["rapido"] * t_r + n["completo"] * t_c) / 3600
    info = {"moscas_total": len(confs), "pendientes_rapido": n["rapido"], "pendientes_completo": n["completo"],
            "s_por_mosca_rapida": round(t_r, 1), "s_por_mosca_completa": round(t_c, 1), "estimacion_h": round(est_h, 2)}
    DIR_B.mkdir(parents=True, exist_ok=True)
    (DIR_B / "estimacion.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def cmd_correr(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    confs = unicas(configuraciones(m))
    confs.sort(key=lambda c: c["modo"] != "rapido")  # primero todo lo rápido
    pend = [c for c in confs if not hecha(c)]
    print(f"{len(pend)} moscas pendientes de {len(confs)}", flush=True)
    t0 = time.perf_counter()
    for k, c in enumerate(pend):
        correr_una(m, c)
        if k % 10 == 9 or k == len(pend) - 1:
            dt = time.perf_counter() - t0
            print(f"--- {k + 1}/{len(pend)} · {dt / 3600:.2f} h · quedan ~{dt / (k + 1) * (len(pend) - k - 1) / 3600:.1f} h",
                  flush=True)


def cmd_analizar(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    confs = unicas(configuraciones(m))
    reps = {"rapido": replicas("rapido", 12), "completo": replicas("completo", 12)}
    base = {modo: pd.read_csv(DIR_SAL / f"linea_base_{modo}.csv") for modo in reps}
    e = elegibles()
    r_total = m.r_media[e][m.activa[e]].sum()
    principal, extra = decision()
    filas = []
    # Todas las combinaciones (nivel, orden, semilla, modo) que existen en el diseño
    curvas = {(c["nivel"], c["orden"], c["semilla"], c["modo"]) for c in configuraciones(m)}
    por_etq = {c["etiqueta"]: c for c in confs}
    for c in configuraciones(m):
        if not hecha(c):
            continue
        res = mosca(c["etiqueta"], c["modo"], c["semilla_sim"])  # desde la caché
        filas.append({"nivel": c["nivel"], "orden": c["orden"], "semilla": c["semilla"], "modo": c["modo"],
                      "fraccion": c["fraccion"], "n_reemplazadas": len(c["idx"]),
                      "frac_actividad": float(m.r_media[c["idx"]].sum() / r_total),
                      **contra_replicas(res, reps[c["modo"]])})
    for nivel, tipo, s, modo in curvas:  # fracción 0 = réplica original s (mediana contra las demás)
        fila = base[modo].iloc[s % len(base[modo])]
        filas.append({"nivel": nivel, "orden": tipo, "semilla": s, "modo": modo, "fraccion": 0.0, "n_reemplazadas": 0,
                      "frac_actividad": 0.0, **{k: fila[k] for k in base[modo].columns if k != "replica"}})
    df = pd.DataFrame(filas).sort_values(["modo", "nivel", "orden", "semilla", "fraccion"])
    DIR_B.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIR_B / "barrido.csv", index=False)

    pts = []
    for (nivel, tipo, s, modo), d in df.groupby(["nivel", "orden", "semilla", "modo"]):
        fila = {"nivel": nivel, "orden": tipo, "semilla": s, "modo": modo}
        for met in ("distancia_ref", "distancia_z", "distancia_max"):
            for u in (1.0, 2.0, 5.0):
                fila[f"{met}>{u:g}"] = cruce(d.fraccion, d[met], u, x0=0.001)
        fila["n_activas_en_cruce_ref"] = (fila["distancia_ref>1"] * 1068 if np.isfinite(fila["distancia_ref>1"])
                                          else np.nan)
        for p in PRUEBAS:
            fila[f"primera_rota_{p}"] = cruce(d.fraccion, d[f"z_{p}"], UMBRAL, x0=0.001)
        rotas = {p: fila[f"primera_rota_{p}"] for p in PRUEBAS if np.isfinite(fila[f"primera_rota_{p}"])}
        fila["primera_prueba_rota"] = min(rotas, key=rotas.get) if rotas else ""
        pts.append(fila)
    pts = pd.DataFrame(pts)
    pts.to_csv(DIR_B / "puntos_teseo.csv", index=False)

    rapido = pts[pts.modo == "rapido"]
    resumen = rapido.groupby(["nivel", "orden"])[["distancia_ref>1", "distancia_ref>2", "distancia_z>1"]].median()
    print(resumen.round(4).to_string())
    print(rapido.groupby(["orden"]).primera_prueba_rota.value_counts().to_string())
    figuras(df[df.modo == "rapido"], base["rapido"], principal, extra)
    (DIR_B / "resumen.json").write_text(json.dumps({
        "nivel_tasa": principal, "nivel_extra": extra,
        "punto_teseo_ref_mediana": {f"{n}|{o}": float(v) for (n, o), v in resumen["distancia_ref>1"].items()},
        "primera_prueba_rota": {o: g.primera_prueba_rota.value_counts().to_dict() for o, g in rapido.groupby("orden")},
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def figuras(df, base, principal, extra):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    niveles = (principal, *NIVELES_FIJOS)
    colores = dict(zip(niveles, ("#2a78d6", "#eb6834", "#1baf7a", "#e34948")))
    colores[extra] = "#6250d6"
    tinta, tinta2, rejilla, fondo = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    x0 = 0.001
    ticks = [x0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    etiquetas = ["0", "0,2", "0,5", "1", "2", "5", "10", "20", "50", "100"]

    def estilo(ax):
        ax.set_facecolor(fondo)
        ax.grid(axis="both", color=rejilla, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_xscale("log")
        ax.set_yscale("log")

    def xs(f):
        return np.where(np.asarray(f) == 0, x0, f)

    for met, nombre_fig in (("distancia_ref", "distancia_ref_vs_activas.png"), ("distancia_z", "distancia_z_vs_activas.png")):
        fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), facecolor=fondo, sharex=True, sharey=True)
        for ax, tipo in zip(axs.flat, ORDENES):
            estilo(ax)
            ax.axhspan(base[met].min(), base[met].max(), color=tinta2, alpha=0.12, lw=0, label="línea base (12 réplicas)")
            ax.axhline(UMBRAL, color=tinta2, lw=1, ls="--", label=f"umbral = {UMBRAL:g}")
            for nivel in (*niveles, extra):
                d = df[(df.orden == tipo) & (df.nivel == nivel)]
                if d.empty:
                    continue
                g = d.groupby("fraccion")[met]
                ax.fill_between(xs(g.min().index), g.min(), g.max(), color=colores[nivel], alpha=0.16, lw=0)
                ax.plot(xs(g.mean().index), g.mean(), color=colores[nivel], lw=2 if nivel != extra else 1.4,
                        ls="-" if nivel != extra else ":", marker="o", ms=3.5,
                        label=nivel if nivel != extra else f"{nivel} (extra, {len(SEMILLAS_EXTRA)} semillas)")
            ax.set_title(f"orden {tipo.replace('_', ' ')}", loc="left", fontsize=11, color=tinta)
            ax.set_xticks(ticks, etiquetas)
        for ax in axs[1]:
            ax.set_xlabel("% de neuronas ACTIVAS reemplazadas (0 dibujado a la izquierda)")
        for ax in axs[:, 0]:
            ax.set_ylabel(f"{met} (rms z)")
        axs[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
        fig.suptitle(f"Fase 2c · {met} vs. fracción de neuronas activas reemplazadas (3 semillas; línea = media, banda = rango)",
                     x=0.01, ha="left", fontsize=12, color=tinta)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(DIR_B / nombre_fig, dpi=170, facecolor=fondo)
        plt.close(fig)

    pruebas_col = {"azucar": "#2a78d6", "amargo": "#eb6834", "agua": "#1baf7a", "jo_ce": "#eda100", "jo_todas": "#6250d6"}
    fig, axs = plt.subplots(len(ORDENES), len(niveles), figsize=(16, 13), facecolor=fondo, sharex=True, sharey=True)
    for r_, tipo in enumerate(ORDENES):
        for c_, nivel in enumerate(niveles):
            ax = axs[r_, c_]
            estilo(ax)
            d = df[(df.orden == tipo) & (df.nivel == nivel)].groupby("fraccion").mean(numeric_only=True)
            ax.axhline(UMBRAL, color=tinta2, lw=1, ls="--")
            for p in PRUEBAS:
                ax.plot(xs(d.index), d[f"z_{p}"], color=pruebas_col[p], lw=1.6, marker="o", ms=2.5, label=p)
            ax.set_title(f"{nivel} · {tipo.replace('_', ' ')}", loc="left", fontsize=9.5, color=tinta)
            ax.set_xticks([x0, 0.01, 0.1, 1.0], ["0", "1", "10", "100"])
            if r_ == len(ORDENES) - 1:
                ax.set_xlabel("% activas reemplazadas")
            if c_ == 0:
                ax.set_ylabel("rms z de la prueba")
    axs[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("¿Qué circuito se rompe primero? (media de 3 semillas; z por prueba; usa ambas varianzas)",
                 x=0.01, ha="left", fontsize=12, color=tinta)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(DIR_B / "pruebas_vs_activas.png", dpi=150, facecolor=fondo)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimar")
    sub.add_parser("correr")
    sub.add_parser("analizar")
    a = ap.parse_args()
    {"estimar": cmd_estimar, "correr": cmd_correr, "analizar": cmd_analizar}[a.cmd](a)


if __name__ == "__main__":
    main()
