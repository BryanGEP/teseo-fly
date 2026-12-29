"""Comprobación extra de (b): ¿la GPU da distancia_ref sistemáticamente mayor que la CPU?

En la validación, 3 de las 4 moscas reemplazadas quedaron en GPU por encima del
máximo de CPU. Aquí se corren 2 de ellas con 5 semillas NUEVAS en cada motor.
Solo cambia la semilla de simulación: las neuronas reemplazadas y sus
parámetros son los mismos (las entradas de results/gpu/entradas/ y la misma
config de preparar_gpu.moscas).

  b_tasa_filtrada_tope_aleatorio_s0_f050p0_c   (c), 5 %
  crit_tasa_filtrada_tope_s0_sola122180        CB4058 sola

REGLA, fijada antes de correr (solo con las semillas nuevas, sin agregar más
después de ver el resultado): para cada mosca, diferencia de medias GPU − CPU
en distancia_ref (contra las 12 réplicas originales de CPU) con su intervalo
del 95 % de Welch (t con los grados de libertad de Welch–Satterthwaite,
redondeados hacia abajo).
  - Si los dos intervalos incluyen el 0: no se detecta sesgo (se reporta el
    ancho, porque 5 semillas no descartan uno pequeño).
  - Si alguno excluye el 0: hay sesgo; se reporta su tamaño y hay que buscar
    la causa antes de usar la GPU en la Fase 3.

Uso:
  python experiments/gpu/sesgo_b.py cpu        (venv de CPU)
  python experiments/gpu/sesgo_b.py gpu        (venv de GPU, PATH limpio)
  python experiments/gpu/sesgo_b.py analizar   (venv de CPU)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments"))
sys.path.insert(0, str(RAIZ / "experiments" / "gpu"))
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np

MOSCAS = ("b_tasa_filtrada_tope_aleatorio_s0_f050p0_c", "crit_tasa_filtrada_tope_s0_sola122180")
K = 5
# t de Student bilateral al 95 % por grados de libertad (1..30); más allá, 1,96.
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042]


def semilla_cpu(k):
    from fase2_teseo import SEMILLA
    return SEMILLA + 800_000 + 1000 * k


def semilla_gpu(k):
    from correr_gpu import SEMILLA
    return SEMILLA + 9500 + k


def cmd_cpu():
    from fase2_teseo import DIR_SAL, mosca
    from preparar_gpu import moscas
    from teseo.reemplazo import ModelosReemplazo

    cfgs = moscas(ModelosReemplazo.cargar(DIR_SAL / "modelos.npz"))
    for etq in MOSCAS:
        for k in range(1, K + 1):
            mosca(f"{etq}_extra{k}", "completo", semilla_cpu(k), config=cfgs[etq])
    print("cpu listo", flush=True)


def cmd_gpu():
    import correr_gpu as cg

    mot = cg.motor()
    for etq in MOSCAS:
        d = cg.cargar(etq)
        for k in range(1, K + 1):
            ruta = cg.DIR_GPU / "moscas" / f"{etq}_extra{k}.npz"
            if ruta.exists():
                continue
            tasas, R, seg = cg.correr_mosca(mot, d, semilla_gpu(k), 128)
            np.savez_compressed(ruta, tasas=tasas, R=R, condiciones=d["condiciones"], salidas=d["salidas"],
                                meta=np.array([json.dumps({"segundos": seg, "lote": 128, "semilla": semilla_gpu(k)})]))
            print(f"{etq}_extra{k}: {seg:.0f} s", flush=True)
    print("gpu listo", flush=True)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    gl = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = T975[int(np.floor(gl)) - 1] if gl < 31 else 1.96
    dif = a.mean() - b.mean()
    return dif, dif - t * se, dif + t * se, gl


def cmd_analizar():
    from comparar_gpu import DIR_GPU, cpu, gpu
    from fase2_teseo import contra_replicas, replicas

    reps = replicas("completo", 12)
    out = {"regla": "Welch 95 % de GPU − CPU con 5 semillas nuevas por motor; sesgo si algún IC excluye el 0",
           "moscas": []}
    for etq in MOSCAS:
        g = [contra_replicas(gpu(f"{etq}_extra{k}")[0], reps)["distancia_ref"] for k in range(1, K + 1)]
        c = [contra_replicas(cpu(f"{etq}_extra{k}"), reps)["distancia_ref"] for k in range(1, K + 1)]
        dif, lo, hi, gl = welch(g, c)
        out["moscas"].append({"mosca": etq, "gpu": g, "cpu": c, "media_gpu": float(np.mean(g)),
                              "media_cpu": float(np.mean(c)), "dif": float(dif), "ic95": [float(lo), float(hi)],
                              "ancho_ic": float(hi - lo), "gl_welch": float(gl),
                              "dif_relativa": float(dif / np.mean(c)), "incluye_0": bool(lo <= 0 <= hi)})
    out["sesgo_detectado"] = not all(m["incluye_0"] for m in out["moscas"])
    (DIR_GPU / "sesgo_b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"cpu": cmd_cpu, "gpu": cmd_gpu, "analizar": cmd_analizar}[sys.argv[1]]()
