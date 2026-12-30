"""Fase 3, batería ampliada: registro de la original, entradas para la GPU y copias (c).

Subcomandos (venv de CPU):
  registro   corre la mosca original con la batería ampliada en CPU (motor
             oficial, `registrar=True`, misma semilla que el registro de la Fase 2)
             y guarda results/fase3/ampliada/registro.npz (R, E por condición).
  entradas   escribe results/fase3/ampliada/entradas.npz para correr.py (sin copias).
  copias     ¿sirven las copias (c) de la Fase 2 para la batería ampliada?
             Cuenta las activas (elegibles que disparan en el registro ampliado),
             las activas nuevas, y compara el ajuste de la Fase 2 con uno nuevo
             sobre las 48 condiciones. Escribe copias.json. NO cambia las copias.
  fijar_copias [fase2|reajuste]
             escribe copias.npz (reajuste) o copias_fase2.npz (control) con las
             activas y los parámetros (c).
  piloto_lista  las 40 del piloto anterior + 20 activas nuevas al azar -> piloto.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments"))
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np
import pandas as pd

DIR_A = RAIZ / "results" / "fase3" / "ampliada"
NIVEL = "tasa_filtrada_tope"


def _ids():
    from teseo.simulacion import RUTA_COMP_630
    ids = pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64")
    return ids, {int(f): i for i, f in enumerate(ids)}


def elegibles_ampliada(f2i) -> np.ndarray:
    from teseo.bateria import BATERIA_AMPLIADA, candidatos
    from teseo.reemplazo import elegibles
    excl = {f2i[i] for i in candidatos(BATERIA_AMPLIADA)}
    e = elegibles()
    return e[~np.isin(e, list(excl))]


def cmd_registro():
    from fase2_teseo import semilla_replica
    from teseo.bateria import BATERIA_AMPLIADA, correr_bateria

    DIR_A.mkdir(parents=True, exist_ok=True)
    res, R, E = correr_bateria("registro_ampliada", semilla_replica(0), n_run=20, t_run_ms=1000.0,
                               registrar=True, bateria=BATERIA_AMPLIADA)
    np.savez_compressed(DIR_A / "registro.npz", R=R, E=E, condiciones=np.array(res.condiciones))
    print("registro:", R.shape)


def cmd_entradas():
    from teseo.bateria import BATERIA_AMPLIADA, LECTURAS, candidatos, condiciones, salidas

    DIR_A.mkdir(parents=True, exist_ok=True)
    ids, f2i = _ids()
    cand_ids = candidatos(BATERIA_AMPLIADA)
    cand = np.array([f2i[c] for c in cand_ids], dtype=np.int64)
    pos = {c: k for k, c in enumerate(cand_ids)}
    conds = condiciones(BATERIA_AMPLIADA)
    tasas = np.zeros((len(conds), len(cand)), np.float32)
    est = np.zeros((len(conds), len(cand)), bool)
    for ci, (_, d) in enumerate(conds):
        for f, r in d.items():
            tasas[ci, pos[f]] = r
            est[ci, pos[f]] = True
    sal = salidas().flywire_id.to_numpy().astype(np.int64)
    np.savez_compressed(DIR_A / "entradas.npz", cand=cand, tasas=tasas, estimulada=est,
                        condiciones=np.array([c for c, _ in conds]), salidas=sal,
                        idx_salidas=np.array([f2i[int(i)] for i in sal]),
                        idx_mn9=np.array([f2i[LECTURAS["MN9"]], f2i[LECTURAS["MN9_contra"]]]), n=len(ids))
    print(len(conds), "condiciones;", len(cand), "neuronas de estímulo")


def cmd_copias():
    from fase2_teseo import DIR_SAL
    from teseo.reemplazo import ModelosReemplazo, ajustar

    ids, f2i = _ids()
    reg = dict(np.load(DIR_A / "registro.npz"))
    R, E = reg["R"].astype(float), reg["E"].astype(float)
    conds = [str(c) for c in reg["condiciones"]]
    nuevas = np.array([not any(c.startswith(p + "@") for p in ("azucar", "amargo", "agua", "jo_ce", "jo_todas"))
                       for c in conds])
    m2 = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    el = elegibles_ampliada(f2i)
    act_amp = el[R[:, el].max(0) > 0]
    act_f2 = el[m2.activa[el]]
    act_nuevas = np.setdiff1d(act_amp, act_f2)
    act_solo_orig = act_amp[R[~nuevas][:, act_amp].max(0) > 0]

    # Predicción (c) de la Fase 2 en cada condición: min(tope, max(0, g·E + b))
    def pred(g, b, tope, idx):
        return np.minimum(tope[idx], np.maximum(0, g[idx] * E[:, idx] + b[idx]))

    def r2(y, p):
        sst = ((y - y.mean(0)) ** 2).sum(0)
        return np.where(sst > 0, 1 - ((y - p) ** 2).sum(0) / np.where(sst > 0, sst, 1), np.nan)

    m3 = ajustar(R, E)
    viejas = act_f2[np.isin(act_f2, act_amp)]
    p2 = pred(m2.g_r, m2.b_r, m2.r_max, viejas)
    p3 = pred(m3.g_r, m3.b_r, m3.r_max, viejas)
    y = R[:, viejas]
    tasa_nueva = y[nuevas]
    out = {
        "n_elegibles": int(len(el)),
        "activas_fase2_entre_elegibles": int(len(act_f2)),
        "activas_ampliada": int(len(act_amp)),
        "activas_nuevas": int(len(act_nuevas)),
        "activas_fase2_que_ya_no_disparan": int(len(np.setdiff1d(act_f2, act_amp))),
        "activas_nuevas_por_clase": None,
        "viejas": {
            "n": int(len(viejas)),
            "r2_mediano_48_cond_ajuste_fase2": float(np.nanmedian(r2(y, p2))),
            "r2_mediano_48_cond_reajuste": float(np.nanmedian(r2(y, p3))),
            "r2_mediano_32_originales_ajuste_fase2": float(np.nanmedian(r2(y[~nuevas], p2[~nuevas]))),
            "r2_mediano_32_originales_reajuste": float(np.nanmedian(r2(y[~nuevas], p3[~nuevas]))),
            "superan_su_tope_fase2_en_condiciones_nuevas": int((tasa_nueva.max(0) > m2.r_max[viejas] * 1.05 + 0.5).sum()),
            "error_absoluto_mediano_hz_condiciones_nuevas_fase2": float(np.median(np.abs(tasa_nueva - p2[nuevas]))),
            "error_absoluto_mediano_hz_condiciones_nuevas_reajuste": float(np.median(np.abs(tasa_nueva - p3[nuevas]))),
            "cambio_relativo_mediano_g": float(np.median(np.abs(m3.g_r[viejas] - m2.g_r[viejas]) /
                                                         np.maximum(np.abs(m2.g_r[viejas]), 1e-30))),
        },
        "nuevas": {
            "n": int(len(act_nuevas)),
            "tasa_media_hz_mediana": float(np.median(R[:, act_nuevas].mean(0))) if len(act_nuevas) else None,
            "tasa_max_hz_mediana": float(np.median(R[:, act_nuevas].max(0))) if len(act_nuevas) else None,
            "r2_mediano_reajuste": float(np.nanmedian(m3.r2_tasa_tope[act_nuevas])) if len(act_nuevas) else None,
            "disparan_tambien_en_condiciones_originales": int(np.isin(act_nuevas, act_solo_orig).sum()),
        },
    }
    from teseo.bateria import anotaciones
    a = anotaciones().set_index("root_id")
    cl = pd.Series([a.super_class.get(int(ids[i]), "sin_anotar") for i in act_nuevas]).value_counts()
    out["activas_nuevas_por_clase"] = cl.to_dict()
    # por prueba nueva: cuántas activas nuevas disparan en ella
    out["activas_nuevas_por_prueba"] = {p: int((R[[c.startswith(p + "@") for c in conds]][:, act_nuevas].max(0) > 0).sum())
                                        for p in ("lplc2", "lc4", "lc16", "ir94e")}
    np.savez_compressed(DIR_A / "reajuste.npz", g=m3.g_r, b=m3.b_r, r_max=m3.r_max, activa=m3.activa, r2_t=m3.r2_tasa_tope,
                        activas=act_amp, activas_nuevas=act_nuevas, activas_fase2=act_f2)
    (DIR_A / "copias.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_fijar_copias(fuente: str):
    from fase2_teseo import DIR_SAL
    from teseo.motor import _compactar
    from teseo.reemplazo import ModelosReemplazo

    rj = dict(np.load(DIR_A / "reajuste.npz"))
    act = rj["activas"]
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    if fuente == "reajuste":
        m.g_r, m.b_r, m.r_max = rj["g"], rj["b"], rj["r_max"]
    elif fuente != "fase2":
        raise SystemExit("fuente: fase2 | reajuste")
    modo, a, b, c = _compactar(m.configurar(NIVEL, act))
    reg = dict(np.load(DIR_A / "registro.npz"))
    nombre = "copias.npz" if fuente == "reajuste" else "copias_fase2.npz"
    np.savez_compressed(DIR_A / nombre, activas=act, modo=modo[act], a=a[act], b=b[act], c=c[act],
                        tasa_media=reg["R"][:, act].mean(0), activas_nuevas=rj["activas_nuevas"],
                        fuente_copias=np.array(fuente))
    print(f"copias {fuente} -> {nombre}: {len(act)} activas")


def cmd_piloto_lista():
    """Las 40 del piloto anterior + 20 al azar entre las activas nuevas (semilla fija 20261230)."""
    rj = dict(np.load(DIR_A / "reajuste.npz"))
    reg = dict(np.load(DIR_A / "registro.npz"))
    p = pd.read_csv(RAIZ / "results" / "fase3" / "piloto.csv")
    rng = np.random.default_rng(20261230)
    nuevas = rng.choice(rj["activas_nuevas"], 20, replace=False)
    p = pd.concat([p, pd.DataFrame({"indice": nuevas.astype(int), "grupo": "nueva"})], ignore_index=True)
    p["tasa_media_ampliada_hz"] = reg["R"][:, p.indice].mean(0)
    assert np.isin(p.indice, rj["activas"]).all()
    p.to_csv(DIR_A / "piloto.csv", index=False)
    print(p.groupby("grupo").size().to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fijar_copias":
        cmd_fijar_copias(sys.argv[2])
    else:
        {"registro": cmd_registro, "entradas": cmd_entradas, "copias": cmd_copias,
         "piloto_lista": cmd_piloto_lista}[cmd]()
