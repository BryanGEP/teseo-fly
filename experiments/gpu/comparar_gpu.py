"""Compara el motor de prueba en GPU con el motor oficial de CPU (corre en el venv de CPU).

  1. distancia_ref (y z por prueba) de cada mosca de GPU contra las 12 réplicas
     originales de CPU, frente a la misma mosca corrida en CPU.
  2. Réplicas originales de GPU: entre sí (línea base GPU) y contra CPU.
  3. Tasa por neurona (32 condiciones × 127 400): GPU original frente a CPU
     original, comparado con CPU frente a CPU (dos registros con semillas distintas).

Escribe results/gpu/validacion.csv, results/gpu/tasas_neurona.json y
results/gpu/validacion.json, y lo imprime.

Uso (en WSL, venv de CPU): python experiments/gpu/comparar_gpu.py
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
    R_cpu1 = np.load(DIR_SAL / "registro_s0.npz", allow_pickle=True)["R"]
    R_cpu2 = np.load(DIR_SAL / "registros" / "original.npz")["R"]
    activas = np.flatnonzero((R_cpu1.max(0) > 0) | (R_cpu2.max(0) > 0) | (R_gpu[0].max(0) > 0))
    tasas = {"n_activas_union": int(len(activas)),
             "cpu_vs_cpu": comparar_tasas(R_cpu1, R_cpu2, activas),
             "gpu_vs_cpu": comparar_tasas(R_gpu[0], R_cpu1, activas),
             "gpu_vs_gpu": comparar_tasas(R_gpu[0], R_gpu[1], activas),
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


if __name__ == "__main__":
    main()
