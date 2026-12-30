"""Fase 3: ¿reproduce el modelo ORIGINAL las pruebas candidatas a la batería ampliada?

Solo simula la mosca original (sin reemplazos), en GPU. Sirve para decidir qué
pruebas entran; no mira ninguna mosca reemplazada.

Candidatas (lado derecho salvo que se diga otra cosa):
  lplc2        LPLC2 derechas → fibra gigante (DNp01).  Ache et al. 2019, Curr Biol 29:1073.
  lc4          LC4 derechas   → fibra gigante (DNp01).  von Reyn et al. 2017, Neuron; Ache et al. 2019.
  lc16         LC16 derechas  → MDN (retroceso).        Sen et al. 2017, Curr Biol 27:766.
  jo_f         JON-F          → aBN1 NO responde.       Shiu et al. 2024 (Fig. 5G-H, imagen de calcio).
  jo_ce_ctrl   JON-CE         → aBN1 sí (control de jo_f; ya está en la batería).
  ir94e        Ir94e (azúcar fijo a 100 Hz) → MN9 baja.  Shiu et al. 2024 (Fig. 3B; conducta Fig. 3D).
  azucar_izq   azúcar izquierdo → MN9, más la contralateral. Shiu et al. 2024 (Fig. S1D; solo modelo).
  azucar_agua  azúcar 40 + agua 40 → MN9 más que cada una sola. Shiu et al. 2024 (Fig. 4E; validación indirecta).

CRITERIO DE "REPRODUCE" (fijado antes de correr):
  activadoras (lplc2, lc4, lc16, azucar_izq): la salida llega a >= 5 Hz en la
      frecuencia más alta, es mayor en la más alta que en la más baja, y es
      ESPECÍFICA: en DNp01 lplc2 y lc4 superan a lc16; en MDN lc16 supera a lplc2 y lc4.
      azucar_izq además: MN9 contralateral > MN9 ipsilateral en la más alta.
      CORRECCIÓN HECHA DESPUÉS DE VER LOS DATOS (29-dic-2026): la versión fijada
      tomaba como contralateral al azúcar izquierdo la MN9 de `neuronas.MN9`, pero
      esa es la que el azúcar DERECHO activa más (Shiu la llama contralateral a
      él). Con la convención de Shiu, la contralateral al azúcar izquierdo es
      `neuronas.MN9_CONTRALATERAL`. La prueba no entra en la batería de todos modos.
  jo_f: aBN1 < 2 Hz en todas las frecuencias, y jo_ce_ctrl la lleva a >= 5 Hz.
  ir94e: MN9 con Ir94e a 200 Hz < MN9 con Ir94e a 0 Hz (azúcar fijo), y la
      caída es mayor que el doble del error estándar de la diferencia.
  azucar_agua: MN9 con ambas > la suma de MN9 con cada una sola.

Subcomandos:
  preparar   (venv de CPU) escribe results/fase3/candidatas_entradas.npz
  correr     (venv de GPU) escribe results/fase3/candidatas_registro.npz
  informe    (venv de CPU) escribe results/fase3/candidatas.json y candidatas.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments" / "gpu"))

import numpy as np
import pandas as pd

DIR_F3 = RAIZ / "results" / "fase3"
N_RUN = 20
T_MS = 1000.0
SEMILLA = 20261230
FREQS = (20, 40, 80, 120, 160, 200)
FREQS_JO = (40, 80, 120, 160, 200, 220)
FREQS_IR = (0, 20, 40, 80, 120, 160, 200)


def azucar_izquierdo():
    nb = json.loads((RAIZ / "external" / "Drosophila_brain_model" / "figures.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][76]["source"])
    bloque = src.split("neu_sugar_left = [")[1].split("]")[0]
    return [int(x) for x in re.findall(r"\d{15,}", bloque)]


def cmd_preparar():
    from teseo import neuronas as N
    from teseo.bateria import anotaciones
    from teseo.simulacion import RUTA_COMP_630

    ids = pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64")
    f2i = {int(f): i for i, f in enumerate(ids)}
    a = anotaciones()
    a = a[a.root_id.isin(f2i)]
    tipo = lambda t, lado=None: [int(x) for x in a[(a.cell_type == t) & ((a.side == lado) if lado else True)].root_id]
    grupos = {
        "lplc2": tipo("LPLC2", "right"), "lc4": tipo("LC4", "right"), "lc16": tipo("LC16", "right"),
        "jo_f": N.JON_F, "jo_ce": N.JON_CE, "ir94e": N.IR94E_DER, "azucar": N.AZUCAR_DER,
        "azucar_izq": azucar_izquierdo(), "agua": N.AGUA_DER,
    }
    lecturas = {"DNp01": tipo("DNp01"), "MDN": tipo("MDN"), "aBN1": [N.ABN1], "MN9": [N.MN9],
                "MN9_contra": [N.MN9_CONTRALATERAL]}
    conds = []  # (nombre, {grupo: Hz})
    for g in ("lplc2", "lc4", "lc16"):
        conds += [(f"{g}@{f}", {g: f}) for f in FREQS]
    conds += [(f"jo_f@{f}", {"jo_f": f}) for f in FREQS_JO]
    conds += [(f"jo_ce_ctrl@{f}", {"jo_ce": f}) for f in FREQS_JO]
    conds += [(f"ir94e@{f}", {"azucar": 100, "ir94e": f}) for f in FREQS_IR]
    conds += [(f"azucar_izq@{f}", {"azucar_izq": f}) for f in FREQS]
    conds += [("azucar_agua@azucar40", {"azucar": 40}), ("azucar_agua@agua40", {"agua": 40}),
              ("azucar_agua@ambas40", {"azucar": 40, "agua": 40})]
    cand = sorted({f2i[i] for g in grupos.values() for i in g})
    pos = {c: k for k, c in enumerate(cand)}
    tasas = np.zeros((len(conds), len(cand)), np.float32)
    est = np.zeros((len(conds), len(cand)), bool)
    for ci, (_, d) in enumerate(conds):
        for g, hz in d.items():
            for i in grupos[g]:
                tasas[ci, pos[f2i[i]]] = hz
                est[ci, pos[f2i[i]]] = True
    np.savez_compressed(DIR_F3 / "candidatas_entradas.npz", cand=np.array(cand), tasas=tasas, estimulada=est,
                        condiciones=np.array([c for c, _ in conds]), n=len(ids),
                        **{f"lectura_{k}": np.array([f2i[i] for i in v]) for k, v in lecturas.items()},
                        **{f"n_{g}": len(v) for g, v in grupos.items()})
    print({g: len(v) for g, v in grupos.items()}, {k: len(v) for k, v in lecturas.items()}, len(conds), "condiciones")


def cmd_correr():
    import time
    import torch
    import correr_gpu as cg
    from motor_gpu import Ensayos, pasos

    d = dict(np.load(DIR_F3 / "candidatas_entradas.npz"))
    n = int(d["n"])
    mot = cg.motor()
    C = len(d["condiciones"])
    trabajos = [(c, k) for c in range(C) for k in range(N_RUN)]
    R = np.zeros((C, N_RUN, n), np.uint16)
    z = np.zeros(n, np.int8)
    zf = np.zeros(n, np.float32)
    t0 = time.perf_counter()
    for j in range(0, len(trabajos), 128):
        tr = trabajos[j:j + 128]
        B = len(tr)
        rep = lambda x: np.broadcast_to(x[None], (B, n))
        cs = [c for c, _ in tr]
        e = Ensayos(d["cand"], d["tasas"][cs], d["estimulada"][cs], rep(z), rep(zf), rep(zf), rep(zf))
        cu = mot.correr(e, pasos(T_MS), SEMILLA * 1000 + j).cpu().numpy()
        for (c, k), x in zip(tr, cu):
            R[c, k] = x
    torch.cuda.synchronize()
    np.savez_compressed(DIR_F3 / "candidatas_registro.npz", R=R, condiciones=d["condiciones"], t_run_ms=T_MS)
    print(f"{len(trabajos)} ensayos en {time.perf_counter() - t0:.0f} s")


def cmd_informe():
    d = dict(np.load(DIR_F3 / "candidatas_entradas.npz"))
    r = dict(np.load(DIR_F3 / "candidatas_registro.npz"))
    R = r["R"].astype(float) / (T_MS / 1000)  # (C, K, N) Hz
    conds = [str(c) for c in r["condiciones"]]
    lec = {k[len("lectura_"):]: d[k] for k in d if k.startswith("lectura_")}
    filas = []
    for ci, c in enumerate(conds):
        prueba, nivel = c.split("@")
        fila = {"prueba": prueba, "nivel": nivel}
        for nombre, idx in lec.items():
            x = R[ci][:, idx].mean(1)  # media de la lectura por ensayo
            fila[nombre] = x.mean()
            fila[nombre + "_ee"] = x.std(ddof=1) / np.sqrt(len(x))
        filas.append(fila)
    df = pd.DataFrame(filas)
    df.to_csv(DIR_F3 / "candidatas.csv", index=False)
    g = lambda p, col: df[df.prueba == p][col].to_numpy()
    out = {}
    for p, col in (("lplc2", "DNp01"), ("lc4", "DNp01"), ("lc16", "MDN"), ("azucar_izq", "MN9")):
        x = g(p, col)
        out[p] = {"salida": col, "min_frec": float(x[0]), "max_frec": float(x[-1]),
                  "dosis": bool(x[-1] >= 5 and x[-1] > x[0])}
    dn = {p: g(p, "DNp01")[-1] for p in ("lplc2", "lc4", "lc16")}
    md = {p: g(p, "MDN")[-1] for p in ("lplc2", "lc4", "lc16")}
    out["lplc2"]["especifica"] = bool(dn["lplc2"] > dn["lc16"])
    out["lc4"]["especifica"] = bool(dn["lc4"] > dn["lc16"])
    out["lc16"]["especifica"] = bool(md["lc16"] > md["lplc2"] and md["lc16"] > md["lc4"])
    izq = df[(df.prueba == "azucar_izq")].iloc[-1]
    out["azucar_izq"]["especifica_con_etiqueta_original"] = bool(izq.MN9 > izq.MN9_contra)
    out["azucar_izq"]["especifica"] = bool(izq.MN9_contra > izq.MN9)  # corregido después de ver los datos
    out["azucar_izq"]["etiqueta_corregida_despues_de_ver_datos"] = True
    out["azucar_izq"]["MN9_contralateral_vs_ipsilateral"] = [float(izq.MN9_contra), float(izq.MN9)]
    for p in ("lplc2", "lc4", "lc16", "azucar_izq"):
        out[p]["reproduce"] = out[p]["dosis"] and out[p]["especifica"]
    jf, jc = g("jo_f", "aBN1"), g("jo_ce_ctrl", "aBN1")
    out["jo_f"] = {"aBN1_max_jo_f": float(jf.max()), "aBN1_max_jo_ce": float(jc.max()),
                   "reproduce": bool(jf.max() < 2 and jc.max() >= 5)}
    ir = df[df.prueba == "ir94e"]
    a0, a1 = ir.iloc[0], ir.iloc[-1]
    caida = a0.MN9 - a1.MN9
    ee = float(np.hypot(a0.MN9_ee, a1.MN9_ee))
    out["ir94e"] = {"MN9_ir0": float(a0.MN9), "MN9_ir200": float(a1.MN9), "caida": float(caida), "ee": ee,
                    "reproduce": bool(caida > 2 * ee)}
    aa = df[df.prueba == "azucar_agua"].set_index("nivel").MN9
    out["azucar_agua"] = {"azucar40": float(aa["azucar40"]), "agua40": float(aa["agua40"]),
                          "ambas40": float(aa["ambas40"]),
                          "reproduce": bool(aa["ambas40"] > aa["azucar40"] + aa["agua40"])}
    (DIR_F3 / "candidatas.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df[["prueba", "nivel", "DNp01", "MDN", "aBN1", "MN9", "MN9_contra"]].round(1).to_string(index=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    {"preparar": cmd_preparar, "correr": cmd_correr, "informe": cmd_informe}[sys.argv[1]]()
