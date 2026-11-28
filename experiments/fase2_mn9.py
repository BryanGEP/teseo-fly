"""Fase 2d, parte 2: ¿qué presinápticas de MN9 rompen a la mosca por sí solas?

En la Fase 2d, la neurona crítica de cada semilla resultó ser una
presináptica directa de MN9 (la lectura de las tres pruebas de gusto) muy
activa en gusto. Aquí:

  1. Cada una de las presinápticas de MN9 (o de MN9 contralateral) activas y
     reemplazables que disparan a > 5 Hz en las pruebas de gusto se reemplaza
     sola, con (c) tasa_filtrada_tope, en modo completo, con la semilla de
     simulación del barrido para la semilla 0.
  2. Semilla 1: se verifica que la crítica sea la presináptica de la
     posición 25 del orden aleatorio. Prefijos de 21, 24, 25 y 41 (justo antes
     de la siguiente presináptica, en la 42), las 41 sin la 25, y la 25 sola.

Subcomandos:
  correr    corre lo que falte (reanudable por la caché de moscas)
  analizar  tabla por neurona, comparación de rasgos y verificación de la semilla 1

Uso (en WSL): python experiments/fase2_mn9.py correr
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

from fase2_critica import (DIR_C, Experimento, anotaciones_completas, conectividad, nivel, perfiles)
from fase2_teseo import DIR_SAL, PRUEBAS
from teseo.bateria import LECTURAS
from teseo.reemplazo import _tabla_neuronas

HZ_GUSTO = 5.0
GUSTO = ("azucar", "amargo", "agua")
UMBRAL = 1.0           # umbral principal de distancia_ref
LINEA_BASE = 0.97      # máximo de la línea base de pares en modo completo
S_VERIF = 1
K_VERIF = (21, 24, 25, 41)


def presinapticas_mn9(e: Experimento) -> pd.DataFrame:
    """Presinápticas de MN9 / MN9 contralateral, activas, reemplazables y con > 5 Hz en gusto."""
    tabla = _tabla_neuronas()
    a = {f: i for i, f in enumerate(tabla.flywire_id.values)}
    c = conectividad()
    mn9, mn9c = a[LECTURAS["MN9"]], a[LECTURAS["MN9_contra"]]
    sobre = c[c.Postsynaptic_Index.isin([mn9, mn9c])]
    ipsi = sobre[sobre.Postsynaptic_Index == mn9].groupby("Presynaptic_Index").Connectivity.sum()
    contra = sobre[sobre.Postsynaptic_Index == mn9c].groupby("Presynaptic_Index").Connectivity.sum()
    reg = np.load(DIR_SAL / "registro_s0.npz", allow_pickle=True)
    prueba = np.array([str(x).split("@")[0] for x in reg["condiciones"]])
    hz_gusto = reg["R"][np.isin(prueba, GUSTO)].mean(0)
    reemplazables = set(e.orden(0).tolist())  # activas y elegibles
    idx = sorted(i for i in set(ipsi.index) | set(contra.index) if i in reemplazables and hz_gusto[i] > HZ_GUSTO)
    df = pd.DataFrame({"indice": idx})
    df["sinapsis_mn9_ipsi"] = df.indice.map(ipsi).fillna(0).astype(int)
    df["sinapsis_mn9_contra"] = df.indice.map(contra).fillna(0).astype(int)
    df["sinapsis_mn9"] = df.sinapsis_mn9_ipsi + df.sinapsis_mn9_contra
    df["hz_gusto"] = hz_gusto[df.indice].round(2)
    for s in (0, 1, 2):
        o = e.orden(s)
        pos = {int(i): k + 1 for k, i in enumerate(o)}
        df[f"posicion_s{s}"] = df.indice.map(pos)
    return df


def verificar_semilla_1(e: Experimento, pre: pd.DataFrame) -> dict:
    o = e.orden(S_VERIF)
    pos = sorted(pre[f"posicion_s{S_VERIF}"])
    p1 = pos[0]
    assert p1 == K_VERIF[2] and pos[1] == K_VERIF[3] + 1, f"posiciones inesperadas: {pos[:3]}"
    i = int(o[p1 - 1])
    out = {"semilla": S_VERIF, "posicion_critica_predicha": p1, "indice": i}
    for k in K_VERIF:
        out[f"prefijo_{k}"] = e.prefijo(S_VERIF, k)
    k = K_VERIF[3]
    sin = o[:k][o[:k] != i]
    out[f"prefijo_{k}_sin_{p1}"] = e.correr(f"crit_{nivel()}_s{S_VERIF}_k{k:03d}_sin{i}", S_VERIF, sin)
    out["sola"] = e.correr(f"crit_{nivel()}_s{S_VERIF}_sola{i}", S_VERIF, [i])
    return out


def cmd_correr(args):
    e = Experimento()
    pre = presinapticas_mn9(e)
    print(f"{len(pre)} presinápticas de MN9 activas en gusto", flush=True)
    t0 = time.perf_counter()
    verificar_semilla_1(e, pre)
    print(f"=== semilla 1 verificada · {(time.perf_counter() - t0) / 3600:.2f} h", flush=True)
    for k, i in enumerate(pre.indice):
        e.correr(f"crit_{nivel()}_s0_sola{i}", 0, [i])
        if k % 5 == 4:
            print(f"--- {k + 1}/{len(pre)} solas · {(time.perf_counter() - t0) / 3600:.2f} h", flush=True)


def mejor_umbral(x: pd.Series, y: pd.Series):
    """Umbral único sobre un rasgo que mejor separa rompe/no rompe (exactitud, dirección)."""
    mejor = (0.0, np.nan, "")
    for u in np.unique(x):
        for dir_, pred in ((">=", x >= u), ("<=", x <= u)):
            acc = float((pred == y).mean())
            if acc > mejor[0]:
                mejor = (acc, float(u), dir_)
    return mejor


def cmd_analizar(args):
    e = Experimento()
    pre = presinapticas_mn9(e)
    tabla = _tabla_neuronas()
    filas = [{"indice": int(i), **e.correr(f"crit_{nivel()}_s0_sola{i}", 0, [int(i)])} for i in pre.indice]
    res = pd.DataFrame(filas)
    perf = perfiles(list(pre.indice), e.m, anotaciones_completas(), tabla)
    df = pre.merge(perf, on="indice").merge(res, on="indice")
    df["signo"] = np.sign(df.fraccion_salidas_excitatorias).astype(int)
    df["sinapsis_mn9_con_signo"] = df.signo * df.sinapsis_mn9
    df["impulso_mn9"] = df.sinapsis_mn9 * df.hz_gusto            # sinapsis × Hz: carga que llega a MN9
    df["rompe"] = df.distancia_ref > UMBRAL
    df["fuera_linea_base"] = df.distancia_ref > LINEA_BASE
    df["pruebas_rotas"] = df.apply(lambda r: ", ".join(p for p in PRUEBAS if r[f"z_{p}"] > UMBRAL), axis=1)
    df = df.sort_values("distancia_ref", ascending=False)
    cols = ["indice", "flywire_id", "cell_type", "top_nt", "side", "signo", "sinapsis_mn9_ipsi", "sinapsis_mn9_contra",
            "hz_gusto", "hz_azucar", "hz_amargo", "hz_agua", "tasa_media_hz", "tasa_max_hz", "r2_ajuste",
            "presinapticas", "postsinapticas", "sinapsis_entrada", "sinapsis_salida", "impulso_mn9",
            "distancia_ref", "distancia_z", *[f"z_{p}" for p in PRUEBAS], "rompe", "pruebas_rotas",
            "posicion_s0", "posicion_s1", "posicion_s2"]
    DIR_C.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(DIR_C / "presinapticas_mn9.csv", index=False)

    rasgos = ["sinapsis_mn9", "sinapsis_mn9_ipsi", "sinapsis_mn9_contra", "sinapsis_mn9_con_signo", "hz_gusto",
              "impulso_mn9", "tasa_media_hz", "tasa_max_hz", "presinapticas", "postsinapticas", "sinapsis_salida",
              "r2_ajuste", "signo"]
    comp = []
    for r in rasgos:
        acc, u, d = mejor_umbral(df[r], df.rompe)
        comp.append({"rasgo": r, "mediana_rompen": df.loc[df.rompe, r].median(),
                     "mediana_no_rompen": df.loc[~df.rompe, r].median(),
                     "spearman_con_distancia": df[r].rank().corr(df.distancia_ref.rank()),
                     "mejor_umbral": f"{d} {u:g}", "exactitud": acc})
    comp = pd.DataFrame(comp).sort_values("exactitud", ascending=False)
    comp.to_csv(DIR_C / "rasgos_rompen.csv", index=False)
    nt = pd.crosstab(df.top_nt, df.rompe)
    ver = verificar_semilla_1(e, pre)
    resumen = {"n": len(df), "rompen_umbral_1": int(df.rompe.sum()),
               "fuera_linea_base_0_97": int(df.fuera_linea_base.sum()),
               "por_neurotransmisor": nt.to_dict(),
               "semilla_1": {k: (v["distancia_ref"] if isinstance(v, dict) else v) for k, v in ver.items()}}
    (DIR_C / "resumen_mn9.json").write_text(json.dumps(resumen, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(df[cols].round(2).to_string(index=False))
    print(comp.round(3).to_string(index=False))
    print(nt)
    print(json.dumps(resumen, indent=2, default=float))
    print({k: v for k, v in ver.items() if isinstance(v, dict)} and
          pd.DataFrame({k: v for k, v in ver.items() if isinstance(v, dict)}).T[
              ["distancia_ref", *[f"z_{p}" for p in PRUEBAS]]].round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre, f in (("correr", cmd_correr), ("analizar", cmd_analizar)):
        sub.add_parser(nombre).set_defaults(f=f)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
