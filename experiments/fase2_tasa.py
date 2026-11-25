"""Fase 2b, Paso 1: variantes del nivel "tasa" antes del barrido completo.

Compara, con las mismas semillas (números aleatorios comunes):

    tasa                 control: el nivel del piloto (debe dar lo mismo que antes)
    tasa_tope            (a) tope por neurona = su tasa máxima observada
    tasa_filtrada        (b) entrada v − v_0 = g filtrada con 20 ms
    tasa_filtrada_tope   (c) (a) + (b)

Pruebas por variante:
    neurona_58hz   reemplazar solo la neurona más activa (modo completo, semilla de la validación)
    f100_s0/s1     reemplazar todas las elegibles (modo rápido, semillas del piloto)
    hubs_f002      2 % de hubs primero (donde "tasa" falló peor en el piloto)
    aleat_f020     20 % aleatorio
    registro_f100  todas reemplazadas, con registro de la tasa de cada neurona
                   (modo completo): R² *dentro de la red* de cada neurona activa

Criterios (pedido): neurona de 58 Hz dentro de la línea base; R² mediano ≥ 0,95;
al 100 %, la varianza entre ensayos ≤ 3 veces la original.

Uso (WSL):  python experiments/fase2_tasa.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from fase2_teseo import DIR_SAL, SEMILLA, contra_replicas, mosca, neuronas_validacion, replicas, semilla_replica
from teseo.reemplazo import VARIANTES_TASA, ModelosReemplazo, elegibles, orden, primeras


def razon_varianza(res, reps) -> float:
    """Mediana, sobre las réplicas, de var_media(res) / var_media(réplica) en las características activas."""
    out = []
    for r in reps:
        act = (r.tasas.max(axis=1) > 0) | (res.tasas.max(axis=1) > 0)
        out.append(res.tasas.var(axis=1, ddof=1)[act].mean() / r.tasas.var(axis=1, ddof=1)[act].mean())
    return float(np.median(out))


def r2_en_red(R_orig, R_var, idx) -> np.ndarray:
    """R² por neurona entre sus tasas por condición en la mosca original y en la reemplazada."""
    o, v = R_orig[:, idx].astype(float), R_var[:, idx].astype(float)
    ss_tot = ((o - o.mean(0)) ** 2).sum(0)
    ss_res = ((v - o) ** 2).sum(0)
    return np.where(ss_tot > 0, 1 - ss_res / np.where(ss_tot > 0, ss_tot, 1), np.nan)


def main():
    t_ini = time.perf_counter()
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    reps_c = replicas("completo", 12)
    reps_r = replicas("rapido", 12)
    e = elegibles()
    activas = e[m.activa[e]]
    n58 = neuronas_validacion(m)["mas_activa"]
    reg = np.load(DIR_SAL / "registro_s0.npz")
    R_orig = reg["R"]

    # Referencia de la varianza: cada réplica contra las demás
    var_base = [razon_varianza(r, [x for x in reps_r if x is not r]) for r in reps_r]

    pruebas = [
        ("neurona_58hz", "completo", SEMILLA + 300_000, [n58]),
        ("f100_s0", "rapido", SEMILLA + 100_000, e),
        ("f100_s1", "rapido", SEMILLA + 200_000, e),
        ("hubs_f002", "rapido", SEMILLA + 100_000, primeras(orden("hubs_primero", 0), 0.02)),
        ("aleat_f020", "rapido", SEMILLA + 100_000, primeras(orden("aleatorio", 0), 0.20)),
    ]
    filas, resumen = [], {}
    for var in VARIANTES_TASA:
        t0 = time.perf_counter()
        for nombre, modo, sem, idx in pruebas:
            res = mosca(f"v6_{var}_{nombre}", modo, sem, config=m.configurar(var, idx))
            reps = reps_c if modo == "completo" else reps_r
            fila = {"variante": var, "prueba": nombre, "modo": modo, "n_reemplazadas": len(idx),
                    **contra_replicas(res, reps)}
            if nombre.startswith("f100"):
                fila["razon_varianza"] = razon_varianza(res, reps)
            filas.append(fila)
        res, R, _ = mosca(f"v6_{var}_registro_f100", "completo", semilla_replica(0), config=m.configurar(var, e),
                          registrar=True)
        r2 = r2_en_red(R_orig, R, activas)
        tasa_rel = float(R[:, activas].mean() / R_orig[:, activas].mean())
        df_v = pd.DataFrame([f for f in filas if f["variante"] == var]).set_index("prueba")
        r2_aj = m.r2_tasa_tope if var.endswith("_tope") else m.r2_tasa
        resumen[var] = {
            "r2_ajuste_mediana": float(np.nanmedian(r2_aj[activas])),
            "r2_en_red_100pct_mediana": float(np.nanmedian(r2)),
            "r2_en_red_100pct_frac_mayor_0.9": float(np.nanmean(r2 > 0.9)),
            "tasa_activas_100pct_relativa": tasa_rel,
            "neurona_58hz_distancia_ref": float(df_v.loc["neurona_58hz", "distancia_ref"]),
            "neurona_58hz_distancia_z": float(df_v.loc["neurona_58hz", "distancia_z"]),
            "neurona_58hz_distancia_max": float(df_v.loc["neurona_58hz", "distancia_max"]),
            "f100_distancia_ref": float(df_v.loc[["f100_s0", "f100_s1"], "distancia_ref"].mean()),
            "f100_distancia_z": float(df_v.loc[["f100_s0", "f100_s1"], "distancia_z"].mean()),
            "f100_pearson": float(df_v.loc[["f100_s0", "f100_s1"], "pearson"].mean()),
            "f100_razon_varianza": float(df_v.loc[["f100_s0", "f100_s1"], "razon_varianza"].mean()),
            "hubs_f002_distancia_ref": float(df_v.loc["hubs_f002", "distancia_ref"]),
            "aleat_f020_distancia_ref": float(df_v.loc["aleat_f020", "distancia_ref"]),
            "tiempo_min": round((time.perf_counter() - t0) / 60, 1),
        }
        print(json.dumps({var: resumen[var]}, indent=2, ensure_ascii=False), flush=True)

    # Línea base = rango de los 66 pares de réplicas (el mismo criterio de la validación del piloto).
    base_c = pd.read_csv(DIR_SAL / "linea_base_completo_pares.csv")
    lim = {"distancia_ref": float(base_c.distancia_ref.max()), "distancia_z": float(base_c.distancia_z.max()),
           "distancia_max": float(base_c.distancia_max.max())}
    for var, r in resumen.items():
        r["criterios"] = {
            "neurona_58hz_en_linea_base": r["neurona_58hz_distancia_ref"] <= lim["distancia_ref"],
            "r2_ajuste_mediana_>=0.95": r["r2_ajuste_mediana"] >= 0.95,
            "varianza_100pct_<=3x": r["f100_razon_varianza"] <= 3.0,
        }
    pd.DataFrame(filas).to_csv(DIR_SAL / "variantes_tasa.csv", index=False)
    salida = {"limite_linea_base_completo": lim,
              "razon_varianza_entre_replicas": {"min": float(min(var_base)), "max": float(max(var_base))},
              "variantes": resumen, "tiempo_total_min": round((time.perf_counter() - t_ini) / 60, 1)}
    (DIR_SAL / "variantes_tasa.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")

    # ¿El control reproduce el piloto (motor v5)?
    for nombre, etq in (("f100_s0", "tasa_aleatorio_s0_f100"), ("hubs_f002", "tasa_hubs_primero_s0_f002")):
        from teseo.bateria import ResultadoBateria
        a = ResultadoBateria.cargar(DIR_SAL / "moscas" / "rapido" / f"{etq}.npz")
        b = ResultadoBateria.cargar(DIR_SAL / "moscas" / "rapido" / f"v6_tasa_{nombre}.npz")
        print(f"Control {nombre} idéntico al piloto: {np.array_equal(a.tasas, b.tasas)}")

    tabla = pd.DataFrame({v: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "criterios"}
                          for v, r in resumen.items()})
    print(tabla.to_string())
    print(json.dumps({v: r["criterios"] for v, r in resumen.items()}, indent=2))


if __name__ == "__main__":
    main()
