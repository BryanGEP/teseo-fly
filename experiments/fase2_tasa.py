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

Uso (WSL):  python experiments/fase2_tasa.py [--variantes tasa_filtrada_tope tasa_regular]
            python experiments/fase2_tasa.py --solo-cv-original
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


def registro(nombre: str, config=None):
    """Registro (modo completo, semilla de registro_s0) con tasas y CV de ISI por neurona; en caché."""
    from teseo.bateria import correr_bateria

    ruta = DIR_SAL / "registros" / f"{nombre}.npz"
    if ruta.exists():
        d = np.load(ruta)
        return d["R"], d["CV"]
    print(f">>> registro {nombre}", flush=True)
    _, R, _, CV = correr_bateria(f"reg_{nombre}", semilla_replica(0), n_run=20, t_run_ms=1000.0, config=config,
                                 registrar=True, isi=True)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, R=R, CV=CV)
    return R, CV


def main(variantes):
    t_ini = time.perf_counter()
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    reps_c = replicas("completo", 12)
    reps_r = replicas("rapido", 12)
    e = elegibles()
    activas = e[m.activa[e]]
    n58 = neuronas_validacion(m)["mas_activa"]
    R_orig, CV_orig = registro("original")
    assert np.array_equal(R_orig, np.load(DIR_SAL / "registro_s0.npz")["R"]), "el registro original cambió"

    # Referencia de la varianza: cada réplica contra las demás
    var_base = [razon_varianza(r, [x for x in reps_r if x is not r]) for r in reps_r]

    pruebas = [
        ("neurona_58hz", "completo", SEMILLA + 300_000, [n58]),
        ("f100_s0", "rapido", SEMILLA + 100_000, e),
        ("f100_s1", "rapido", SEMILLA + 200_000, e),
        ("hubs_f002", "rapido", SEMILLA + 100_000, primeras(orden("hubs_primero", 0), 0.02)),
        ("aleat_f020", "rapido", SEMILLA + 100_000, primeras(orden("aleatorio", 0), 0.20)),
    ]
    ruta_csv, ruta_json = DIR_SAL / "variantes_tasa.csv", DIR_SAL / "variantes_tasa.json"
    previo = json.loads(ruta_json.read_text(encoding="utf-8")) if ruta_json.exists() else {"variantes": {}}
    filas_prev = pd.read_csv(ruta_csv) if ruta_csv.exists() else pd.DataFrame(columns=["variante"])
    filas, resumen = [], dict(previo["variantes"])
    for var in variantes:
        t0 = time.perf_counter()
        for nombre, modo, sem, idx in pruebas:
            res = mosca(f"v6_{var}_{nombre}", modo, sem, config=m.configurar(var, idx))
            reps = reps_c if modo == "completo" else reps_r
            fila = {"variante": var, "prueba": nombre, "modo": modo, "n_reemplazadas": len(idx),
                    **contra_replicas(res, reps)}
            if nombre.startswith("f100"):
                fila["razon_varianza"] = razon_varianza(res, reps)
            filas.append(fila)
        R, CV = registro(f"{var}_f100", m.configurar(var, e))
        r2 = r2_en_red(R_orig, R, activas)
        tasa_rel = float(R[:, activas].mean() / R_orig[:, activas].mean())
        df_v = pd.DataFrame([f for f in filas if f["variante"] == var]).set_index("prueba")
        r2_aj = m.r2_tasa_tope if ("tope" in var or var == "tasa_regular") else m.r2_tasa
        resumen[var] = {
            "r2_ajuste_mediana": float(np.nanmedian(r2_aj[activas])),
            "r2_en_red_100pct_mediana": float(np.nanmedian(r2)),
            "r2_en_red_100pct_frac_mayor_0.9": float(np.nanmean(r2 > 0.9)),
            "tasa_activas_100pct_relativa": tasa_rel,
            "cv_isi_100pct_mediana": float(np.nanmedian(CV[activas])),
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
    filas_prev = filas_prev[~filas_prev.variante.isin(variantes)]
    pd.concat([filas_prev, pd.DataFrame(filas)], ignore_index=True).to_csv(ruta_csv, index=False)
    salida = {"limite_linea_base_completo": lim,
              "razon_varianza_entre_replicas": {"min": float(min(var_base)), "max": float(max(var_base))},
              "cv_isi_original_mediana": float(np.nanmedian(CV_orig[activas])),
              "cv_isi_original_p10_p90": [float(np.nanpercentile(CV_orig[activas], q)) for q in (10, 90)],
              "cv_isi_original_n_neuronas": int(np.isfinite(CV_orig[activas]).sum()),
              "variantes": resumen}
    ruta_json.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")

    tabla = pd.DataFrame({v: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "criterios"}
                          for v, r in resumen.items()})
    print(tabla.to_string())
    print(json.dumps({k: v for k, v in salida.items() if k.startswith("cv_")}, indent=2))
    print(json.dumps({v: r["criterios"] for v, r in resumen.items()}, indent=2))
    print(f"Tiempo: {(time.perf_counter() - t_ini) / 60:.1f} min")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variantes", nargs="+", default=list(VARIANTES_TASA))
    ap.add_argument("--solo-cv-original", action="store_true", help="solo mide el CV de ISI de la mosca original")
    a = ap.parse_args()
    if a.solo_cv_original:
        m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
        e = elegibles()
        _, CV = registro("original")
        cv = CV[e[m.activa[e]]]
        print(json.dumps({"mediana": float(np.nanmedian(cv)), "p10": float(np.nanpercentile(cv, 10)),
                          "p25": float(np.nanpercentile(cv, 25)), "p75": float(np.nanpercentile(cv, 75)),
                          "p90": float(np.nanpercentile(cv, 90)), "n": int(np.isfinite(cv).sum()),
                          "n_activas": int(len(cv))}, indent=2))
    else:
        main(a.variantes)
