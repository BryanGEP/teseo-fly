"""La copia (c) aislada de verdad: con la entrada original y su propio disparo al azar.

Cada neurona activa recibe una "sombra": una unidad (c) (tasa filtrada + tope,
con sus parámetros ajustados) agregada al final del NeuronGroup, que recibe
EXACTAMENTE las mismas sinapsis de entrada que la neurona original (mismos
presinápticos, pesos y retardo) pero no tiene sinapsis de salida. La red es la
mosca original intacta; la sombra ve los mismos spikes de entrada que su
neurona en cada ensayo y dispara con su propio azar, sin realimentar a nadie.

Así se miden las 1 068 activas en una sola corrida de la batería (32
condiciones × 20 ensayos de 1 s, mismo motor de CPU). Semilla: la de los
registros (semilla_replica(0)); los números aleatorios de las sombras
desplazan los del estímulo, así que la parte original no es bit a bit igual al
registro de referencia (es otra realización de la original).

Salidas en results/fase2/copia_aislada/:
  registro.npz  R_sombra (C, K), R_original_misma_corrida (C, K), indices (K,)
  comparacion.csv por neurona: R² del ajuste, R² aislado con azar, R² en la
                red (c), techo de ruido, sesgo real de la copia aislada (Hz)
  por_tasa.csv  medianas y descomposición de la brecha por grupo de tasa
  mn9.json      rho de |sesgo| × salida total y de la salida total sola frente
                a la distancia_ref de las 49 presinápticas de MN9 (una sola
                comparación, decidida antes de correr)

Uso (en WSL, venv de CPU):
  python experiments/fase2_copia_aislada.py correr
  python experiments/fase2_copia_aislada.py analizar
  python experiments/fase2_copia_aislada.py figura     (descomposicion.png)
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

from fase2_teseo import DIR_SAL, elegibles, semilla_replica
from fase2_tasa import r2_en_red
from teseo.reemplazo import ModelosReemplazo

DIR_C = DIR_SAL / "copia_aislada"
SEMILLAS_RUIDO = (20, 21)
BINS_TASA = ((0, 1, "< 1 Hz"), (1, 5, "1–5 Hz"), (5, np.inf, "> 5 Hz"), (0, np.inf, "todas"))
N_BOOT = 10_000


def activas(m: ModelosReemplazo) -> np.ndarray:
    e = elegibles()
    return e[m.activa[e]]


# ---------------------------------------------------------------- simulación
def mosca_con_sombras(objetivos: np.ndarray, t_run_ms: float = 1000.0):
    """MoscaCompilada con una sombra (sin salidas) por cada índice de `objetivos`."""
    from brian2 import ms

    from teseo.bateria import candidatos
    from teseo.motor import DIR_BUILD, MoscaCompilada, _huella_build
    from teseo.simulacion import parametros_shiu

    K = len(objetivos)

    class MoscaConSombras(MoscaCompilada):
        def _crear_modelo(self, p):
            from brian2 import NeuronGroup, SpikeMonitor, Synapses

            from teseo.motor import _DTYPES, _EQS_EXTRA, _RESET, _UMBRAL

            df = pd.read_parquet(self.ruta_con, columns=["Presynaptic_Index", "Postsynaptic_Index",
                                                         "Excitatory x Connectivity"])
            pre, post = df.Presynaptic_Index.to_numpy(), df.Postsynaptic_Index.to_numpy()
            w = df["Excitatory x Connectivity"].to_numpy()
            # sinapsis de entrada de cada objetivo, duplicadas hacia su sombra
            pos = np.full(self.n_neuronas, -1, dtype=np.int64)
            pos[objetivos] = np.arange(K)
            sel = pos[post] >= 0
            self.n_sinapsis_sombra = int(sel.sum())
            pre_t = np.concatenate([pre, pre[sel]])
            post_t = np.concatenate([post, self.n_neuronas + pos[post[sel]]])
            w_t = np.concatenate([w, w[sel]])
            neu = NeuronGroup(N=self.n_neuronas + K, model=p["eqs"] + _EQS_EXTRA, method="linear",
                              threshold=_UMBRAL, reset=_RESET, refractory="rfc", name="default_neurons",
                              namespace=dict(p), dtype=_DTYPES)
            neu.v = p["v_0"]
            neu.g = 0
            neu.rfc = p["t_rfc"]
            syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=p["t_dly"], name="default_synapses")
            syn.connect(i=pre_t, j=post_t)
            syn.w = w_t * p["w_syn"]
            return neu, syn, SpikeMonitor(neu)

    params = parametros_shiu(t_run=t_run_ms * ms)
    cand = candidatos()
    import hashlib

    from teseo.simulacion import RUTA_COMP_630, RUTA_CON_630

    h = _huella_build(cand, params, RUTA_COMP_630, RUTA_CON_630) + hashlib.sha256(objetivos.tobytes()).hexdigest()[:8]
    mosca = MoscaConSombras(cand, params, dir_build=DIR_BUILD / f"sombras_{h}")
    mosca.n_original = mosca.n_neuronas
    mosca.n_neuronas += K  # preparar() arma rfc y config de largo N + K
    return mosca


def cmd_correr(args):
    from teseo.bateria import condiciones
    from teseo.motor import MODOS, ConfigNeuronas
    from teseo.simulacion import GB_POR_PROCESO, TOPE_PROCESOS, n_proc_seguro, semilla_ensayo

    DIR_C.mkdir(parents=True, exist_ok=True)
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    obj = activas(m)
    K = len(obj)
    t0 = time.perf_counter()
    mosca = mosca_con_sombras(obj)
    N0 = mosca.n_original
    print(f">>> compilado en {time.perf_counter() - t0:.0f} s; {K} sombras, {mosca.n_sinapsis_sombra} sinapsis duplicadas",
          flush=True)
    cfg = ConfigNeuronas.original(N0 + K)
    s = N0 + np.arange(K)
    cfg.modo[s] = MODOS["tasa_filtrada"]
    cfg.g_r[s], cfg.b_r[s], cfg.tope[s] = m.g_r[obj], m.b_r[obj], m.r_max[obj]

    n_run, t_s = 20, 1.0
    conds = condiciones()
    semilla = semilla_replica(0)
    trabajos = []
    for c, (nombre, tasas_hz) in enumerate(conds):
        a = mosca.preparar(tasas_hz, config=cfg)
        trabajos += [(a, semilla_ensayo(semilla, nombre, k), f"sombras__{c}_{k}") for k in range(n_run)]
    n_proc = args.n_proc or n_proc_seguro(GB_POR_PROCESO["standalone"], TOPE_PROCESOS["standalone"])
    t1 = time.perf_counter()
    res = mosca.correr_lote(trabajos, n_proc)
    print(f">>> {len(trabajos)} ensayos en {time.perf_counter() - t1:.0f} s ({n_proc} procesos)", flush=True)
    Rs = np.zeros((len(conds), K), np.float32)
    Ro = np.zeros((len(conds), K), np.float32)
    for t, tr in enumerate(res):
        c = t // n_run
        cuenta = np.zeros(N0 + K, np.float32)
        if tr:
            u = np.fromiter(tr.keys(), dtype=np.int64)
            cuenta[u] = [len(v) for v in tr.values()]
        Rs[c] += cuenta[s] / t_s / n_run
        Ro[c] += cuenta[obj] / t_s / n_run
    np.savez_compressed(DIR_C / "registro.npz", R_sombra=Rs, R_original_misma_corrida=Ro, indices=obj,
                        semilla=semilla, n_run=n_run)
    print(f"listo en {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- análisis
def spearman(x, y) -> float:
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def cmd_analizar(args):
    m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
    d = np.load(DIR_C / "registro.npz")
    obj = d["indices"]
    R0 = np.load(DIR_SAL / "registros" / "original.npz")["R"]                     # referencia
    Rred = np.load(DIR_SAL / "registros" / "tasa_filtrada_tope_f100.npz")["R"]
    Rk = [np.load(DIR_SAL / "registros" / f"original_s{k}.npz")["R"] for k in SEMILLAS_RUIDO]
    K = len(obj)
    # matrices (C, N) con las sombras en la posición de su neurona, para usar r2_en_red
    Rs = np.zeros_like(R0)
    Rs[:, obj] = d["R_sombra"]
    Ro = np.zeros_like(R0)
    Ro[:, obj] = d["R_original_misma_corrida"]
    df = pd.DataFrame({
        "indice": obj, "tasa_media_hz": m.r_media[obj],
        "r2_ajuste": m.r2_tasa_tope[obj],
        "r2_aislado_azar": r2_en_red(R0, Rs, obj),
        "r2_red": r2_en_red(R0, Rred, obj),
        "r2_ruido": np.mean([r2_en_red(R0, R, obj) for R in Rk], 0),
        # misma entrada exacta: sombra frente a su neurona original en la misma corrida
        "r2_sombra_vs_misma_corrida": r2_en_red(Ro, Rs, obj),
        "r2_misma_corrida_vs_ref": r2_en_red(R0, Ro, obj),
        "sesgo_aislado_hz": (d["R_sombra"] - d["R_original_misma_corrida"]).mean(0),
    })
    df.to_csv(DIR_C / "comparacion.csv", index=False)

    filas = []
    for lo, hi, nombre in BINS_TASA:
        s = df[(df.tasa_media_hz >= lo) & (df.tasa_media_hz < hi)]
        e = {c: float((1 - s[c]).median()) for c in ("r2_ajuste", "r2_aislado_azar", "r2_red", "r2_ruido")}
        brecha = e["r2_red"] - e["r2_ajuste"]
        # descomposición aditiva de errores medianos (1 − R², todos contra la misma referencia):
        #   ajuste        = error del ajuste estático
        #   azar_copia    = aislado − ruido − ajuste   (lo que agrega el disparo al azar de la copia)
        #   red           = en la red − aislado
        #   ruido         = techo de ruido (también está dentro del aislado y de la red)
        parte = {"ajuste": e["r2_ajuste"], "ruido": e["r2_ruido"],
                 "azar_copia": e["r2_aislado_azar"] - e["r2_ruido"] - e["r2_ajuste"],
                 "red": e["r2_red"] - e["r2_aislado_azar"]}
        tot = e["r2_red"]
        filas.append({"tasa": nombre, "n": len(s),
                      **{f"r2_{k[3:]}": float(s[k].median()) for k in ("r2_ajuste", "r2_aislado_azar", "r2_red", "r2_ruido")},
                      **{f"error_{k}": v for k, v in parte.items()},
                      **{f"frac_{k}": v / tot for k, v in parte.items()},
                      "r2_sombra_vs_misma_corrida": float(s.r2_sombra_vs_misma_corrida.median()),
                      "sesgo_aislado_hz_mediana": float(s.sesgo_aislado_hz.median()),
                      "frac_aislado_sobre_ruido": float(((1 - s.r2_aislado_azar) > np.maximum(*(1 - r2_en_red(R0, R, s.indice.to_numpy()) for R in Rk))).mean())})
    tab = pd.DataFrame(filas)
    tab.to_csv(DIR_C / "por_tasa.csv", index=False)

    # Una sola comparación, fijada antes de ver los datos: |sesgo real| × salida total vs salida total.
    mn9 = pd.read_csv(DIR_SAL / "critica" / "presinapticas_mn9.csv")
    sg = df.set_index("indice").sesgo_aislado_hz
    mn9["sesgo_aislado_hz"] = mn9.indice.map(sg)
    x_ref = mn9.sinapsis_salida.to_numpy(float)
    x_new = (mn9.sesgo_aislado_hz.abs() * mn9.sinapsis_salida).to_numpy(float)
    y = mn9.distancia_ref.to_numpy(float)
    rng = np.random.default_rng(20261228)
    b = np.empty((N_BOOT, 2))
    for i in range(N_BOOT):
        k = rng.integers(0, len(y), len(y))
        b[i] = spearman(x_ref[k], y[k]), spearman(x_new[k], y[k])
    res = {"n": int(len(y)), "exploratorio": True, "una_sola_comparacion": True,
           "predictor_nuevo": "|sesgo de la copia aislada| × salida total",
           "rho_salida_total": spearman(x_ref, y), "ic95_salida_total": np.percentile(b[:, 0], [2.5, 97.5]).tolist(),
           "rho_nuevo": spearman(x_new, y), "ic95_nuevo": np.percentile(b[:, 1], [2.5, 97.5]).tolist(),
           "dif_nuevo_menos_salida": spearman(x_new, y) - spearman(x_ref, y),
           "ic95_dif": np.percentile(b[:, 1] - b[:, 0], [2.5, 97.5]).tolist(),
           "rho_sesgo_con_signo_solo": spearman(mn9.sesgo_aislado_hz, y),
           "sesgo_aislado_hz_49": {"mediana": float(mn9.sesgo_aislado_hz.median()),
                                   "p10_p90": mn9.sesgo_aislado_hz.quantile([0.1, 0.9]).tolist()}}
    (DIR_C / "mn9.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    mn9[["indice", "cell_type", "distancia_ref", "sinapsis_salida", "sesgo_aislado_hz"]].to_csv(
        DIR_C / "mn9_sesgo_aislado.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(tab.round(3).to_string(index=False))
    print(json.dumps(res, indent=2))


def cmd_figura(args):
    """Barras al 100 %: cómo se reparte el error mediano en la red, por grupo de tasa."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tab = pd.read_csv(DIR_C / "por_tasa.csv")
    partes = [("frac_ruido", "ruido de la medición", "#b4b4b4"),
              ("frac_ajuste", "ajuste estático", "#257de0"),
              ("frac_azar_copia", "copia funcionando (azar y dinámica)", "#f47230"),
              ("frac_red", "residuo en la red (incluye error acumulado)", "#00b894")]
    TINTA, TINTA2 = "#1f1f1f", "#6b6b6b"
    fig, ax = plt.subplots(figsize=(10.5, 4.4), facecolor="white")
    ys = np.arange(len(tab))[::-1]
    for y, (_, f) in zip(ys, tab.iterrows()):
        x0 = 0.0
        for col, _, color in partes:
            w = max(float(f[col]), 0.0)
            ax.barh(y, w, left=x0, height=0.62, color=color, edgecolor="white", lw=2)
            if w >= 0.08:
                ax.text(x0 + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=9,
                        color=TINTA if color == "#b4b4b4" else "white")
            x0 += w
        ax.text(1.015, y, f"1 − R² = {1 - f.r2_red:.2f}", va="center", fontsize=9, color=TINTA2)
    ax.set_yticks(ys, [f"{t}  (n = {n})" for t, n in zip(tab.tasa, tab.n)], color=TINTA)
    ax.set_xlim(0, 1.13)
    ax.set_xticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
    ax.set_xlabel("parte del error mediano en la red (1 − R² frente a la original de referencia)", color=TINTA)
    for _, nombre, color in partes:
        ax.barh(np.nan, 0, color=color, label=nombre)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8.5, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cfcfcf")
    ax.tick_params(colors=TINTA2)
    ax.set_title("Copia (c): cómo se reparte el error dentro de la red, por tasa de disparo\n"
                 "Descomposición aditiva de medianas; el residuo en la red no demuestra retroalimentación",
                 loc="left", fontsize=11, color=TINTA)
    fig.tight_layout()
    fig.savefig(DIR_C / "descomposicion.png", dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("correr")
    p.add_argument("--n-proc", type=int, default=0)
    sub.add_parser("analizar")
    sub.add_parser("figura")
    a = ap.parse_args()
    {"correr": cmd_correr, "analizar": cmd_analizar, "figura": cmd_figura}[a.cmd](a)


if __name__ == "__main__":
    main()
