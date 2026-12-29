"""Compara el motor de prueba en GPU con el motor oficial de CPU (corre en el venv de CPU).

  1. distancia_ref (y z por prueba) de cada mosca de GPU contra las 12 réplicas
     originales de CPU, frente a la misma mosca corrida en CPU.
  2. Réplicas originales de GPU: entre sí (línea base GPU) y contra CPU.
  3. Tasa por neurona (32 condiciones × 127 400): GPU original frente a CPU
     original, comparado con CPU frente a CPU. Los registros de CPU con semillas
     distintas son registros/original_s20.npz y original_s21.npz (techo de ruido
     de la Fase 2); registro_s0.npz y registros/original.npz son la misma semilla.

Escribe results/gpu/validacion.csv, results/gpu/tasas_neurona.json y
results/gpu/validacion.json, y lo imprime.

Uso (en WSL, venv de CPU): python experiments/gpu/comparar_gpu.py
                           python experiments/gpu/comparar_gpu.py veredicto   (criterio a/b/c)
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

from fase2_teseo import DIR_SAL, PRUEBAS, contra_replicas, replicas
from teseo.bateria import ResultadoBateria
from teseo.identidad import comparar

DIR_GPU = RAIZ / "results" / "gpu"
UMBRAL = 1.0
COLS = ["distancia_ref", "distancia_z", "pearson", *[f"z_{p}" for p in PRUEBAS]]


def gpu(etq) -> tuple[ResultadoBateria, np.ndarray, dict]:
    d = np.load(DIR_GPU / "moscas" / f"{etq}.npz")
    meta = json.loads(str(d["meta"][0]))
    res = ResultadoBateria(d["tasas"].astype(float), list(d["condiciones"]), d["salidas"], etq, meta)
    return res, d["R"], meta


def cpu(etq) -> ResultadoBateria:
    return ResultadoBateria.cargar(DIR_SAL / "moscas" / "completo" / f"{etq}.npz")


def comparar_tasas(Ra, Rb, activas) -> dict:
    a, b = Ra[:, activas].ravel(), Rb[:, activas].ravel()
    la, lb = np.log10(a + 1), np.log10(b + 1)
    return {"pearson_log": float(np.corrcoef(la, lb)[0, 1]), "pearson": float(np.corrcoef(a, b)[0, 1]),
            "razon_tasa_media": float(a.mean() / b.mean()),
            "dif_abs_mediana_hz": float(np.median(np.abs(a - b))),
            "dif_abs_p95_hz": float(np.percentile(np.abs(a - b), 95)),
            "activas_solo_en_una": int(((Ra[:, activas].max(0) > 0) != (Rb[:, activas].max(0) > 0)).sum())}


def main():
    reps = replicas("completo", 12)
    filas = []
    # 1. moscas de validación
    for p in sorted((DIR_GPU / "moscas").glob("*.npz")):
        etq = p.stem
        g, _, meta = gpu(etq)
        fila = {"mosca": etq, "motor": "gpu", "segundos": round(meta["segundos"], 1),
                **{k: v for k, v in contra_replicas(g, reps).items() if k in COLS}}
        filas.append(fila)
        if not etq.startswith("original"):
            c = cpu(etq)
            filas.append({"mosca": etq, "motor": "cpu", "segundos": c.meta.get("pared_s"),
                          **{k: v for k, v in contra_replicas(c, reps).items() if k in COLS}})
    # línea base de CPU (réplicas originales contra las otras 11)
    base = pd.read_csv(DIR_SAL / "linea_base_completo.csv")
    for _, b in base.iterrows():
        filas.append({"mosca": str(b.replica), "motor": "cpu",
                      **{k: b[k] for k in COLS if k in b}})
    df = pd.DataFrame(filas)
    df.to_csv(DIR_GPU / "validacion.csv", index=False)

    # 2. réplicas de GPU entre sí
    g_orig = [gpu(f"original_gpu_s{k}")[0] for k in range(3)]
    pares_gpu = [comparar(g_orig[i], g_orig[j], clasificar=False)["distancia_ref"]
                 for i in range(3) for j in range(3) if i != j]

    # 3. tasas por neurona
    R_gpu = [gpu(f"original_gpu_s{k}")[1] for k in range(3)]
    R_cpu1 = np.load(DIR_SAL / "registros" / "original_s20.npz")["R"]
    R_cpu2 = np.load(DIR_SAL / "registros" / "original_s21.npz")["R"]
    activas = np.flatnonzero((R_cpu1.max(0) > 0) | (R_cpu2.max(0) > 0) | (R_gpu[0].max(0) > 0))
    tasas = {"n_activas_union": int(len(activas)),
             "cpu_vs_cpu": comparar_tasas(R_cpu1, R_cpu2, activas),
             "gpu_vs_cpu": comparar_tasas(R_gpu[0], R_cpu1, activas),
             "gpu_vs_gpu": comparar_tasas(R_gpu[0], R_gpu[1], activas),
             "gpu_vs_gpu_otro_par": comparar_tasas(R_gpu[1], R_gpu[2], activas),
             "gpu_media3_vs_cpu_media2": comparar_tasas(np.mean(R_gpu, 0), (R_cpu1 + R_cpu2) / 2, activas)}
    (DIR_GPU / "tasas_neurona.json").write_text(json.dumps(tasas, indent=2), encoding="utf-8")

    # cruce del umbral: ¿coincide el lado del umbral en CPU y GPU?
    piv = df[~df.mosca.str.startswith("original")].pivot_table(index="mosca", columns="motor", values="distancia_ref")
    piv["mismo_lado_del_umbral"] = (piv.cpu > UMBRAL) == (piv.gpu > UMBRAL)
    resumen = {"distancia_ref_pares_gpu": [min(pares_gpu), max(pares_gpu)],
               "distancia_ref_gpu_originales_vs_cpu": df[(df.motor == "gpu") & df.mosca.str.startswith("original")]
               .distancia_ref.round(3).tolist(),
               "distancia_ref_cpu_linea_base": [float(base.distancia_ref.min()), float(base.distancia_ref.max())],
               "moscas": piv.round(3).reset_index().to_dict("records")}
    (DIR_GPU / "validacion.json").write_text(json.dumps(resumen, indent=2, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print(piv.round(3).to_string())
    print(json.dumps(tasas, indent=2))
    print(json.dumps({k: v for k, v in resumen.items() if k != "moscas"}, indent=2))


CPU_TASAS = ("original", "original_s20", "original_s21")   # 3 registros de CPU con semillas distintas


def veredicto(argv=None):
    """Criterio de validación, fijado ANTES de ver los datos del motor corregido.

    (a) original: las 3 réplicas de GPU quedan a distancia_ref < 1,0 de las 12
        réplicas de CPU y no más de 0,10 por encima del máximo de la línea base de CPU.
    (b) cada mosca reemplazada: CPU con 3 semillas (la corrida original y
        <etq>_cpu1/_cpu2). Si las 3 de CPU no caen del mismo lado de 1,0 → "indecisa".
        Si no: pasa si la GPU cae del mismo lado y |GPU − mediana CPU| ≤ la mayor
        diferencia entre dos semillas de CPU.
    (c) por condición (32): tasa total de todas las neuronas y de las no
        estimuladas, media de 3 semillas de GPU frente a media de 3 de CPU. Hay
        sesgo si |diferencia relativa| > 1 % y además |GPU − CPU| supera la mayor
        diferencia entre dos semillas de CPU en esa condición. Además, prueba de
        signo: sesgo sistemático si ≥ 26 de 32 condiciones tienen el mismo signo
        (p ≈ 0,001 a dos colas).
    """
    reps = replicas("completo", 12)
    base = pd.read_csv(DIR_SAL / "linea_base_completo.csv")
    out = {}
    # (a)
    d_a = [contra_replicas(gpu(f"original_gpu_s{k}")[0], reps)["distancia_ref"] for k in range(3)]
    tope = float(base.distancia_ref.max()) + 0.10
    out["a"] = {"distancia_ref_gpu": d_a, "linea_base_cpu": [float(base.distancia_ref.min()), float(base.distancia_ref.max())],
                "tope": tope, "pasa": bool(all(x < 1.0 and x <= tope for x in d_a))}
    # (b)
    filas = []
    for p in sorted((DIR_GPU / "moscas").glob("*.npz")):
        etq = p.stem
        if etq.startswith("original"):
            continue
        g = contra_replicas(gpu(etq)[0], reps)["distancia_ref"]
        c = [contra_replicas(cpu(e), reps)["distancia_ref"] for e in (etq, f"{etq}_cpu1", f"{etq}_cpu2")]
        lados = {x > UMBRAL for x in c}
        dif_max = max(abs(x - y) for x in c for y in c)
        if len(lados) > 1:
            v = "indecisa"
        else:
            v = "pasa" if ((g > UMBRAL) in lados and abs(g - np.median(c)) <= dif_max) else "falla"
        filas.append({"mosca": etq, "gpu": g, "cpu_semillas": c, "mediana_cpu": float(np.median(c)),
                      "dif_gpu_cpu": g - float(np.median(c)), "dif_max_entre_semillas_cpu": dif_max,
                      "veredicto": v})
    out["b"] = filas
    # (c)
    d0 = np.load(DIR_GPU / "entradas" / "original.npz")
    est = d0["estimulada"]
    cand = d0["cand"]
    G = np.stack([gpu(f"original_gpu_s{k}")[1] for k in range(3)])
    C = np.stack([np.load(DIR_SAL / "registros" / f"{e}.npz")["R"] for e in CPU_TASAS])
    conds = []
    for c in range(G.shape[1]):
        no_est = np.ones(G.shape[2], bool)
        no_est[cand[est[c]]] = False
        for nombre, msk in (("todas", slice(None)), ("no_estimuladas", no_est)):
            g, cc = G[:, c, msk].sum(1), C[:, c, msk].sum(1)
            dif = g.mean() - cc.mean()
            ruido = max(abs(x - y) for x in cc for y in cc)
            rel = dif / cc.mean() if cc.mean() > 0 else 0.0
            conds.append({"condicion": str(d0["condiciones"][c]), "grupo": nombre, "gpu_hz": float(g.mean()),
                          "cpu_hz": float(cc.mean()), "dif_relativa": float(rel),
                          "dif_max_entre_semillas_cpu_hz": float(ruido),
                          "sesgo": bool(abs(rel) > 0.01 and abs(dif) > ruido)})
    tc = pd.DataFrame(conds)
    tc.to_csv(DIR_GPU / "validacion_condiciones.csv", index=False)
    signos = {gr: int((np.sign(t.dif_relativa) > 0).sum()) for gr, t in tc.groupby("grupo")}
    out["c"] = {"condiciones_con_sesgo": tc[tc.sesgo][["condicion", "grupo", "dif_relativa"]].to_dict("records"),
                "positivas_de_32": signos,
                "sesgo_sistematico_por_signo": {gr: bool(s >= 26 or s <= 6) for gr, s in signos.items()},
                "dif_relativa_min_max": [float(tc.dif_relativa.min()), float(tc.dif_relativa.max())]}
    out["c"]["pasa"] = bool(not tc.sesgo.any() and not any(out["c"]["sesgo_sistematico_por_signo"].values()))
    (DIR_GPU / "veredicto.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "veredicto":
        veredicto()
    else:
        main()
