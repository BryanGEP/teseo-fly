"""Fase 2: reemplazo gradual de neuronas ("el barco de Teseo").

Subcomandos (en orden; cada mosca simulada queda en caché en results/fase2/moscas/):

    base --modo completo --n 12   línea base: réplicas de la mosca original (Paso 0)
    base --modo rapido   --n 12   ídem, en modo rápido (para el piloto)
    ajustar                       registra la mosca original y ajusta los reemplazos
    validar                       reemplaza 1 sola neurona con cada nivel
    piloto --estimar              mide el tiempo y estima el costo del barrido
    piloto                        barrido piloto (Paso 3)
    analizar                      curvas, puntos de Teseo y figuras (Paso 4)

Requiere el backend compilado (WSL). Ejemplo:
    wsl -d Ubuntu-24.04 -u root -- bash -lc "export TESEO_DATOS=/root/teseo-fly/data; \\
        cd /mnt/c/.../teseo-fly && /root/teseo-fly/.venv/bin/python experiments/fase2_teseo.py base --modo completo"
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from teseo import DIR_RESULTADOS
from teseo.bateria import BATERIA, ResultadoBateria, correr_bateria
from teseo.identidad import comparar
from teseo.reemplazo import NIVELES, ModelosReemplazo, _tabla_neuronas, ajustar, elegibles, orden, primeras

SEMILLA = 20261124
DIR_SAL = DIR_RESULTADOS / "fase2"
DIR_FASE1 = DIR_RESULTADOS / "fase1" / "moscas"
MODOS = {"completo": {"n_run": 20, "t_run": 1000.0}, "rapido": {"n_run": 10, "t_run": 500.0}}
FRACCIONES = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)
ORDENES_PILOTO = ("aleatorio", "hubs_primero")
SEMILLAS_PILOTO = (0, 1)
UMBRAL = 1.0
PRUEBAS = [p.nombre for p in BATERIA]


def semilla_replica(k: int) -> int:
    return SEMILLA + 1000 * k  # igual que en la Fase 1


# ---------------------------------------------------------------- caché de moscas
def mosca(etiqueta: str, modo: str, semilla: int, config=None, registrar=False, n_proc=0):
    cfg = MODOS[modo]
    ruta = DIR_SAL / "moscas" / modo / f"{etiqueta}.npz"
    candidatas = [ruta]
    if modo == "completo" and etiqueta.startswith("original_s"):
        candidatas.append(DIR_FASE1 / f"{etiqueta}.npz")  # mismas semillas y parámetros
    if not registrar:
        for r in candidatas:
            if r.exists():
                res = ResultadoBateria.cargar(r)
                if res.tasas.shape[1] == cfg["n_run"] and res.meta.get("t_run_ms") == cfg["t_run"]:
                    return res
    print(f">>> {modo}/{etiqueta} (semilla {semilla})", flush=True)
    out = correr_bateria(etiqueta, semilla, n_run=cfg["n_run"], t_run_ms=cfg["t_run"], config=config,
                         registrar=registrar, n_proc=n_proc)
    res = out[0] if registrar else out
    ruta.parent.mkdir(parents=True, exist_ok=True)
    res.guardar(ruta)
    return out


def replicas(modo: str, n: int):
    return [mosca(f"original_s{k}", modo, semilla_replica(k)) for k in range(n)]


def contra_replicas(res: ResultadoBateria, reps) -> dict:
    """Mediana de las métricas de `res` contra cada réplica de referencia."""
    filas = [comparar(r, res, clasificar=False) for r in reps if r.etiqueta != res.etiqueta]
    return pd.DataFrame(filas).median(numeric_only=True).to_dict()


# ---------------------------------------------------------------- subcomandos
def cmd_base(args):
    reps = replicas(args.modo, args.n)
    filas = []
    for i, j in itertools.combinations(range(len(reps)), 2):
        filas.append({"a": reps[i].etiqueta, "b": reps[j].etiqueta,
                      **comparar(reps[i], reps[j], clasificar=(args.modo == "completo"))})
    df = pd.DataFrame(filas)
    df.to_csv(DIR_SAL / f"linea_base_{args.modo}_pares.csv", index=False)
    # Estadístico comparable al de las moscas modificadas: mediana contra las demás réplicas.
    porrep = pd.DataFrame([{"replica": r.etiqueta, **contra_replicas(r, reps)} for r in reps])
    porrep.to_csv(DIR_SAL / f"linea_base_{args.modo}.csv", index=False)
    cols = ["pearson", "distancia_z", "distancia_ref", "distancia_max"] + [f"z_{p}" for p in PRUEBAS] + (["clasificador"] if "clasificador" in df else [])
    resumen = {c: {"mediana": float(df[c].median()), "min": float(df[c].min()), "max": float(df[c].max())} for c in cols}
    resumen["n_replicas"], resumen["n_pares"] = len(reps), len(df)
    resumen["por_replica_mediana"] = {c: {"min": float(porrep[c].min()), "max": float(porrep[c].max())}
                                      for c in ["distancia_z", "distancia_ref", "distancia_max"] + [f"z_{p}" for p in PRUEBAS]}
    (DIR_SAL / f"linea_base_{args.modo}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k in ("pearson", "distancia_z", "distancia_ref", "distancia_max", "clasificador")}, indent=2))


def cmd_ajustar(args):
    t0 = time.perf_counter()
    res, R, E = mosca("registro_s0", "completo", semilla_replica(0), registrar=True)
    ref = ResultadoBateria.cargar(DIR_FASE1 / "original_s0.npz")
    identica = bool(np.array_equal(res.tasas.astype(np.float32), ref.tasas.astype(np.float32)))
    print(f"¿Registro idéntico a original_s0 de la Fase 1 (motor anterior)? {identica}", flush=True)
    np.savez_compressed(DIR_SAL / "registro_s0.npz", R=R, E=E, condiciones=np.array(res.condiciones))
    m = ajustar(R.astype(float), E.astype(float))
    m.guardar(DIR_SAL / "modelos.npz")

    e = elegibles()
    act = m.activa[e]
    r2 = m.r2_tasa[e][act]
    t = _tabla_neuronas()
    resumen = {
        "registro_identico_a_fase1": identica,
        "n_elegibles": int(len(e)),
        "n_elegibles_activas": int(act.sum()),
        "frac_elegibles_activas": float(act.mean()),
        "r2_tasa": {"mediana": float(np.median(r2)), "p10": float(np.percentile(r2, 10)), "p90": float(np.percentile(r2, 90)),
                    "frac_mayor_0.9": float(np.mean(r2 > 0.9))},
        "r2_tasa_tope": {"mediana": float(np.nanmedian(m.r2_tasa_tope[e][act])),
                         "p10": float(np.nanpercentile(m.r2_tasa_tope[e][act], 10))},
        "r_media_activas_hz": {"mediana": float(np.median(m.r_media[e][act])), "max": float(m.r_media[e][act].max())},
        "activas_por_clase": t.set_index("indice").loc[e[act]].clase.value_counts().to_dict(),
        "tiempo_s": round(time.perf_counter() - t0, 1),
    }
    (DIR_SAL / "ajuste.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


def neuronas_validacion(m: ModelosReemplazo) -> dict:
    e = elegibles()
    t = _tabla_neuronas()
    rng = np.random.default_rng(SEMILLA)
    activas = e[m.activa[e]]
    return {
        "aleatoria": int(rng.choice(e)),
        "aleatoria_activa": int(rng.choice(activas)),
        "mas_activa": int(e[np.argmax(m.r_media[e])]),
        "hub": int(e[np.argmax(t.grado.values[e])]),
    }


def cmd_validar(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    reps = replicas("completo", args.n_ref)
    t = _tabla_neuronas()
    filas = []
    for nombre, idx in neuronas_validacion(m).items():
        for k, nivel in enumerate(NIVELES):
            res = mosca(f"val_{nombre}_{nivel}", "completo", SEMILLA + 300_000 + 1000 * k, config=m.configurar(nivel, [idx]))
            filas.append({"neurona": nombre, "indice": idx, "flywire_id": int(t.flywire_id[idx]), "grado": int(t.grado[idx]),
                          "clase": t.clase[idx], "r_media_hz": float(m.r_media[idx]), "r2_tasa": float(m.r2_tasa[idx]),
                          "nivel": nivel, **contra_replicas(res, reps)})
    df = pd.DataFrame(filas)
    df.to_csv(DIR_SAL / "validacion_1_neurona.csv", index=False)
    print(df[["neurona", "nivel", "r_media_hz", "grado", "distancia_z", "distancia_max"]].round(3).to_string(index=False))


def configs_piloto(m: ModelosReemplazo):
    """(etiqueta, nivel, orden, semilla, fracción, semilla_sim, índices) de cada mosca del piloto."""
    out = []
    for tipo in ORDENES_PILOTO:
        for s in SEMILLAS_PILOTO:
            o = orden(tipo, semilla=s)
            for nivel in NIVELES:
                for f in FRACCIONES[1:]:
                    etq = f"{nivel}_{tipo}_s{s}_f{int(round(f * 100)):03d}"
                    out.append((etq, nivel, tipo, s, f, SEMILLA + 100_000 * (s + 1), primeras(o, f)))
    return out


def cmd_piloto(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    confs = configs_piloto(m)
    if args.estimar:
        muestra = [c for c in confs if c[1] == "tasa" and c[2] == "aleatorio" and c[3] == 0 and c[4] in (0.01, 1.0)]
        tiempos = {}
        for etq, nivel, tipo, s, f, sem, idx in muestra:
            t0 = time.perf_counter()
            mosca(etq, "rapido", sem, config=m.configurar(nivel, idx))
            tiempos[f] = time.perf_counter() - t0
        pend = [c for c in confs if not (DIR_SAL / "moscas" / "rapido" / f"{c[0]}.npz").exists()]
        # interpolación lineal del costo con la fracción reemplazada (silenciada/binaria son más baratas: cota superior)
        est = sum(tiempos[0.01] + (tiempos[1.0] - tiempos[0.01]) * (c[4] - 0.01) / 0.99 for c in pend)
        info = {"tiempo_mosca_1pct_s": round(tiempos[0.01], 1), "tiempo_mosca_100pct_s": round(tiempos[1.0], 1),
                "moscas_total": len(confs), "moscas_pendientes": len(pend), "estimacion_h": round(est / 3600, 2)}
        (DIR_SAL / "estimacion_piloto.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2))
        return
    t0 = time.perf_counter()
    for k, (etq, nivel, tipo, s, f, sem, idx) in enumerate(confs):
        mosca(etq, "rapido", sem, config=m.configurar(nivel, idx))
        if k % 10 == 9:
            print(f"--- {k + 1}/{len(confs)} moscas, {(time.perf_counter() - t0) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- análisis
def cruce(fr, d, umbral, x0=0.004):
    """Primera fracción en la que d supera el umbral, interpolada en escala log.

    La fracción 0 se trata como x0 para interpolar. Devuelve 0 si ya se supera en
    la fracción 0 y nan si nunca se supera.
    """
    fr, d = np.asarray(fr, float), np.asarray(d, float)
    lx = np.log10(np.where(fr > 0, fr, x0))
    for i in range(len(fr)):
        if d[i] > umbral:
            if i == 0:
                return float(fr[0])
            t = (umbral - d[i - 1]) / (d[i] - d[i - 1])
            return float(10 ** (lx[i - 1] + t * (lx[i] - lx[i - 1])))
    return float("nan")


def cmd_analizar(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    reps = replicas("rapido", args.n_ref)
    base = pd.read_csv(DIR_SAL / "linea_base_rapido.csv")
    filas = []
    for etq, nivel, tipo, s, f, sem, idx in configs_piloto(m):
        ruta = DIR_SAL / "moscas" / "rapido" / f"{etq}.npz"
        if not ruta.exists():
            continue
        res = ResultadoBateria.cargar(ruta)
        filas.append({"nivel": nivel, "orden": tipo, "semilla": s, "fraccion": f, "n_reemplazadas": len(idx),
                      "pared_s": res.meta.get("total_s"), **contra_replicas(res, reps)})
    # fracción 0 = réplicas originales (mediana contra las demás)
    for nivel, tipo, s in itertools.product(NIVELES, ORDENES_PILOTO, SEMILLAS_PILOTO):
        fila = base.iloc[s % len(base)]
        filas.append({"nivel": nivel, "orden": tipo, "semilla": s, "fraccion": 0.0, "n_reemplazadas": 0,
                      **{k: fila[k] for k in base.columns if k != "replica"}})
    df = pd.DataFrame(filas).sort_values(["nivel", "orden", "semilla", "fraccion"])
    df.to_csv(DIR_SAL / "barrido_piloto.csv", index=False)

    # Puntos de Teseo
    pts = []
    for (nivel, tipo, s), d in df.groupby(["nivel", "orden", "semilla"]):
        fila = {"nivel": nivel, "orden": tipo, "semilla": s}
        for met in ["distancia_z", "distancia_ref", "distancia_max"]:
            for u in (1.0, 2.0, 5.0):
                fila[f"{met}>{u:g}"] = cruce(d.fraccion, d[met], u)
        for p in PRUEBAS:
            fila[f"primera_rota_{p}"] = cruce(d.fraccion, d[f"z_{p}"], UMBRAL)
        pts.append(fila)
    pts = pd.DataFrame(pts)
    pts.to_csv(DIR_SAL / "puntos_teseo.csv", index=False)
    print(pts.round(4).to_string(index=False))
    figuras(df, base, pts)


def figuras(df, base, pts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colores = {"tasa": "#2a78d6", "binaria": "#eb6834", "congelada": "#1baf7a", "silenciada": "#e34948"}
    tinta, tinta2, rejilla, fondo = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    x0 = 0.004  # dónde se dibuja la fracción 0 en el eje logarítmico

    def estilo(ax):
        ax.set_facecolor(fondo)
        ax.grid(axis="both", color=rejilla, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)

    def xs(f):
        return np.where(np.asarray(f) == 0, x0, f)

    # --- Figura 1: distancia vs fracción
    metricas = ["distancia_z", "distancia_ref", "distancia_max"]
    titulos = {"distancia_z": "Promedio", "distancia_ref": "Promedio, varianza solo de la original",
               "distancia_max": "Máximo por prueba"}
    fig, axs = plt.subplots(3, 2, figsize=(13, 13), facecolor=fondo, sharex=True)
    for col, tipo in enumerate(ORDENES_PILOTO):
        for fila_, met in enumerate(metricas):
            ax = axs[fila_, col]
            estilo(ax)
            lo, hi = base[met].min(), base[met].max()
            ax.axhspan(lo, hi, color=tinta2, alpha=0.12, lw=0, label="línea base (12 réplicas)")
            ax.axhline(UMBRAL, color=tinta2, lw=1, ls="--", label=f"umbral = {UMBRAL:g}")
            for nivel in NIVELES:
                d = df[(df.orden == tipo) & (df.nivel == nivel)]
                g = d.groupby("fraccion")[met]
                ax.fill_between(xs(g.min().index), g.min(), g.max(), color=colores[nivel], alpha=0.18, lw=0)
                ax.plot(xs(g.mean().index), g.mean(), color=colores[nivel], lw=2, marker="o", ms=4, label=nivel)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{titulos[met]} · orden {tipo.replace('_', ' ')}", loc="left", fontsize=11, color=tinta)
            if col == 0:
                ax.set_ylabel("Distancia normalizada (rms z)")
            if fila_ == len(metricas) - 1:
                ax.set_xlabel("Fracción de neuronas reemplazadas (0 dibujado a la izquierda)")
                ticks = [x0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
                ax.set_xticks(ticks, ["0"] + [f"{t:g}" for t in ticks[1:]])
    axs[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Fase 2 · ¿Cuándo deja de ser la misma mosca? (2 semillas; línea = media, banda = rango)",
                 x=0.01, ha="left", fontsize=12, color=tinta)
    fig.tight_layout()
    fig.savefig(DIR_SAL / "distancia_vs_fraccion.png", dpi=180, facecolor=fondo)

    # --- Figura 2: qué prueba se rompe primero (z por prueba, orden aleatorio)
    pruebas_col = {"azucar": "#2a78d6", "amargo": "#eb6834", "agua": "#1baf7a", "jo_ce": "#eda100", "jo_todas": "#6250d6"}
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.5), facecolor=fondo, sharex=True, sharey=True)
    for r_, tipo in enumerate(ORDENES_PILOTO):
        for c_, nivel in enumerate(NIVELES):
            ax = axs[r_, c_]
            estilo(ax)
            d = df[(df.orden == tipo) & (df.nivel == nivel)].groupby("fraccion").mean(numeric_only=True)
            ax.axhline(UMBRAL, color=tinta2, lw=1, ls="--")
            for p in PRUEBAS:
                ax.plot(xs(d.index), d[f"z_{p}"], color=pruebas_col[p], lw=1.8, marker="o", ms=3, label=p)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{nivel} · {tipo.replace('_', ' ')}", loc="left", fontsize=10, color=tinta)
            if r_ == 1:
                ticks = [x0, 0.01, 0.1, 1.0]
                ax.set_xticks(ticks, ["0", "0.01", "0.1", "1"])
                ax.set_xlabel("Fracción reemplazada")
            if c_ == 0:
                ax.set_ylabel("rms z de la prueba")
    axs[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("¿Qué circuito se rompe primero? Distancia por prueba de la batería (media de 2 semillas)",
                 x=0.01, ha="left", fontsize=12, color=tinta)
    fig.tight_layout()
    fig.savefig(DIR_SAL / "pruebas_vs_fraccion.png", dpi=170, facecolor=fondo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    b.add_argument("--modo", choices=list(MODOS), required=True)
    b.add_argument("--n", type=int, default=12)
    sub.add_parser("ajustar")
    v = sub.add_parser("validar")
    v.add_argument("--n-ref", type=int, default=12)
    p = sub.add_parser("piloto")
    p.add_argument("--estimar", action="store_true")
    a = sub.add_parser("analizar")
    a.add_argument("--n-ref", type=int, default=12)
    args = ap.parse_args()
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    {"base": cmd_base, "ajustar": cmd_ajustar, "validar": cmd_validar, "piloto": cmd_piloto, "analizar": cmd_analizar}[args.cmd](args)


if __name__ == "__main__":
    main()
