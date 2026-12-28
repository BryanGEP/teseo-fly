"""EXPLORATORIO: ¿el sesgo con signo de la copia predice cuánto rompe cada presináptica de MN9?

Solo datos guardados, sin simular. Para las 49 presinápticas de MN9 activas en
gusto (results/fase2/critica/presinapticas_mn9.csv):

  sesgo_ajuste  sesgo de la copia aislada que SÍ se puede calcular: media sobre
                las 32 condiciones de (predicción del ajuste con la entrada
                original − tasa original), en Hz. Predicción =
                clip(g_r·E + b_r, 0, tope), con E la entrada media guardada
                en registro_s0.npz. Es el sesgo del ajuste estático, no el de la
                unidad estocástica funcionando (ese no está guardado).
  sesgo_red     aproximación con lo guardado: media de (tasa con el 100 %
                reemplazado − tasa original), en Hz (registro de (c) al 100 %).

Predictores, cada uno frente a la distancia_ref de la neurona reemplazada sola
(correlación de rangos de Spearman):
  salida_total                      sinapsis de salida (la referencia, rho ≈ 0,50)
  sesgo × salida_total              con cada sesgo
  sesgo × peso_mn9                  peso con signo sobre MN9 = signo · sinapsis sobre MN9 (ipsi + contra)
y los mismos con |sesgo|. IC del 95 % por bootstrap (10 000 remuestreos de
neuronas) para cada rho y para la diferencia con salida_total (pareada).

Uso (en WSL, venv de CPU): python experiments/fase2_mn9_sesgo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from fase2_teseo import DIR_SAL
from teseo.reemplazo import ModelosReemplazo

N_BOOT = 10_000
SEMILLA_BOOT = 20261227


def rangos(x: np.ndarray) -> np.ndarray:
    """Rangos promedio (empates) por columna."""
    return pd.DataFrame(x).rank().to_numpy()


def spearman_cols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    rx, ry = rangos(X), rangos(y[:, None])[:, 0]
    rx = rx - rx.mean(0)
    ry = ry - ry.mean()
    return (rx * ry[:, None]).sum(0) / np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum())


def main():
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    df = pd.read_csv(DIR_SAL / "critica" / "presinapticas_mn9.csv")
    i = df.indice.to_numpy()
    reg = np.load(DIR_SAL / "registro_s0.npz", allow_pickle=True)
    R0, E0 = reg["R"][:, i].astype(float), reg["E"][:, i].astype(float)
    pred = np.clip(m.g_r[i] * E0 + m.b_r[i], 0, m.r_max[i])
    df["sesgo_ajuste_hz"] = (pred - R0).mean(0)
    R100 = np.load(DIR_SAL / "registros" / "tasa_filtrada_tope_f100.npz")["R"][:, i].astype(float)
    df["sesgo_red_hz"] = (R100 - R0).mean(0)
    df["peso_mn9"] = df.signo * (df.sinapsis_mn9_ipsi + df.sinapsis_mn9_contra)
    df["salida_total"] = df.sinapsis_salida

    pred_cols = {"salida_total": df.salida_total}
    for s in ("sesgo_ajuste_hz", "sesgo_red_hz"):
        for nombre, f in ((s, df[s]), (f"|{s}|", df[s].abs())):
            pred_cols[f"{nombre} × salida_total"] = f * df.salida_total
            pred_cols[f"{nombre} × peso_mn9"] = f * df.peso_mn9
        pred_cols[s] = df[s]
    X = pd.DataFrame(pred_cols)
    y = df.distancia_ref.to_numpy()
    rho = spearman_cols(X.to_numpy(float), y)
    rng = np.random.default_rng(SEMILLA_BOOT)
    boot = np.empty((N_BOOT, X.shape[1]))
    for b in range(N_BOOT):
        k = rng.integers(0, len(y), len(y))
        boot[b] = spearman_cols(X.to_numpy(float)[k], y[k])
    ref = boot[:, 0]
    filas = []
    for j, c in enumerate(X.columns):
        lo, hi = np.nanpercentile(boot[:, j], [2.5, 97.5])
        dif = boot[:, j] - ref
        dlo, dhi = np.nanpercentile(dif, [2.5, 97.5])
        filas.append({"predictor": c, "rho": rho[j], "ic95_bajo": lo, "ic95_alto": hi,
                      "dif_con_salida_total": rho[j] - rho[0], "dif_ic95_bajo": dlo, "dif_ic95_alto": dhi,
                      "p_boot_mejor_que_salida": float(np.mean(dif > 0)) if j else np.nan})
    res = pd.DataFrame(filas)
    sal = DIR_SAL / "critica"
    df[["indice", "cell_type", "top_nt", "distancia_ref", "salida_total", "peso_mn9", "sesgo_ajuste_hz",
        "sesgo_red_hz"]].to_csv(sal / "sesgo_mn9.csv", index=False)
    res.to_csv(sal / "sesgo_mn9_predictores.csv", index=False)
    resumen = {"n": len(df), "n_boot": N_BOOT, "exploratorio": True,
               "sesgo_ajuste_hz": {"mediana": float(df.sesgo_ajuste_hz.median()),
                                   "p10_p90": [float(x) for x in df.sesgo_ajuste_hz.quantile([0.1, 0.9])],
                                   "mediana_abs_relativa_a_tasa": float((df.sesgo_ajuste_hz.abs() / R0.mean(0)).median())},
               "sesgo_red_hz": {"mediana": float(df.sesgo_red_hz.median()),
                                "p10_p90": [float(x) for x in df.sesgo_red_hz.quantile([0.1, 0.9])]}}
    (sal / "sesgo_mn9.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(json.dumps(resumen, indent=2))
    print(df[["indice", "cell_type", "distancia_ref", "sesgo_ajuste_hz", "sesgo_red_hz", "peso_mn9", "salida_total"]]
          .sort_values("distancia_ref", ascending=False).head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
