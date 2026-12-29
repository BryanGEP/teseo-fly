"""Fase 3: líneas base, umbrales y resultados del piloto (venv de CPU, sin simular).

LECTURAS (fijadas antes de ver datos de la Fase 3; ver notes/fase3.md):
  actual     las salidas de la Fase 1–2: todas las motoras y descendentes del
             modelo y las 5 lecturas nombradas (MN9 ×2, aBN1, aDN1, aDN2).
  sin_mn9    la actual sin MN9 ni MN9 contralateral.
  amplia     todas las neuronas que disparan en alguna original completa de GPU
             (activas_ref.npy, que ya incluye las salidas), salvo la reemplazada.

MÉTODO (el de las Fases 1–2): distancia_ref de una mosca = mediana de
distancia_ref contra las 12 réplicas originales (referencia = la réplica).
Línea base de cada lectura y modo = esa misma mediana para cada réplica
contra las otras 11.

UMBRALES:
  actual, completo: 1,0 si el máximo de la línea base de GPU queda en
                    [0,80; 1,00] (en CPU fue 0,82–0,89). Si no, se detiene.
  las demás (y el modo rápido): máximo de su línea base + 0,11 (el margen que
                    hay en CPU entre el máximo, 0,89, y el umbral 1,0).

Subcomandos:
  base     línea base y umbrales; escribe activas_ref.npy y umbrales.json
           (con "seguir": false si el umbral actual no queda cerca de 1,0)
  piloto   distancias de las 40 moscas, comparación con CPU y filtro rápido
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np
import pandas as pd

from teseo.bateria import ResultadoBateria
from teseo.identidad import comparar

DIR_F3 = RAIZ / "results" / "fase3"
N_REPLICAS = 12
UMBRAL = 1.0
RANGO_OK = (0.80, 1.00)
MARGEN = 0.11
LECTURAS = ("actual", "sin_mn9", "amplia")
MODOS = ("completo", "rapido")


def cargar(modo, etq):
    return dict(np.load(DIR_F3 / "moscas" / modo / f"{etq}.npz"))


def lectura(d_ent, nombre, excluir=None) -> np.ndarray:
    if nombre == "actual":
        out = d_ent["idx_salidas"]
    elif nombre == "sin_mn9":
        out = np.setdiff1d(d_ent["idx_salidas"], d_ent["idx_mn9"])
    else:
        out = np.load(DIR_F3 / "activas_ref.npy")
    if excluir is not None:
        out = out[out != excluir]
    return np.sort(out)


def resultado(m, cols, etq) -> ResultadoBateria:
    """ResultadoBateria (tasas en Hz) con las columnas `cols`; las no guardadas valen 0."""
    pos = {int(j): k for k, j in enumerate(m["idx"])}
    C, K = m["cuentas"].shape[:2]
    t = np.zeros((C, K, len(cols)))
    for k, j in enumerate(cols):
        if int(j) in pos:
            t[:, :, k] = m["cuentas"][:, :, pos[int(j)]]
    t_s = float(m["t_run_ms"]) / 1000
    conds = [str(c) for c in np.load(DIR_F3 / "entradas.npz")["condiciones"]]
    return ResultadoBateria(t / t_s, conds, np.asarray(cols), etq, {"t_run_ms": float(m["t_run_ms"])})


def contra(res, reps) -> dict:
    filas = [comparar(r, res, clasificar=False) for r in reps if r.etiqueta != res.etiqueta]
    return pd.DataFrame(filas).median(numeric_only=True).to_dict()


def replicas(modo, cols):
    return [resultado(cargar(modo, f"original_s{k}"), cols, f"original_s{k}") for k in range(1, N_REPLICAS + 1)]


def cmd_base():
    d = dict(np.load(DIR_F3 / "entradas.npz"))
    act = set(d["idx_salidas"].tolist())
    for k in range(N_REPLICAS + 1):
        etq = "referencia" if k == 0 else f"original_s{k}"
        act |= set(cargar("completo", etq)["idx"].tolist())
    np.save(DIR_F3 / "activas_ref.npy", np.array(sorted(act), dtype=np.int64))
    out = {"n_activas_ref": len(act), "lineas_base": {}, "umbrales": {}}
    filas = []
    for modo in MODOS:
        for lec in LECTURAS:
            cols = lectura(d, lec)
            reps = replicas(modo, cols)
            for r in reps:
                filas.append({"modo": modo, "lectura": lec, "replica": r.etiqueta, **contra(r, reps)})
            ref = resultado(cargar(modo, "referencia"), cols, "referencia")
            filas.append({"modo": modo, "lectura": lec, "replica": "referencia", **contra(ref, reps)})
            b = pd.DataFrame([f for f in filas if f["modo"] == modo and f["lectura"] == lec and
                              f["replica"] != "referencia"])
            mx = float(b.distancia_ref.max())
            out["lineas_base"][f"{lec}/{modo}"] = {"min": float(b.distancia_ref.min()), "mediana":
                                                   float(b.distancia_ref.median()), "max": mx,
                                                   "n_columnas": int(len(cols))}
            if lec == "actual" and modo == "completo":
                ok = RANGO_OK[0] <= mx <= RANGO_OK[1]
                out["umbrales"][f"{lec}/{modo}"] = UMBRAL
                out["seguir"] = bool(ok)
                out["motivo"] = (f"máximo de la línea base {mx:.3f} " +
                                 ("dentro" if ok else "FUERA") + f" de {list(RANGO_OK)}")
            else:
                out["umbrales"][f"{lec}/{modo}"] = round(mx + MARGEN, 3)
    pd.DataFrame(filas).to_csv(DIR_F3 / "linea_base.csv", index=False)
    (DIR_F3 / "umbrales.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_piloto():
    d = dict(np.load(DIR_F3 / "entradas.npz"))
    um = json.loads((DIR_F3 / "umbrales.json").read_text(encoding="utf-8"))["umbrales"]
    p = pd.read_csv(DIR_F3 / "piloto.csv")
    filas = []
    reps_cache = {}
    for modo in MODOS:
        for lec in LECTURAS:
            if lec != "amplia":
                reps_cache[(modo, lec)] = replicas(modo, lectura(d, lec))
    for modo in MODOS:
        for i in p.indice:
            m = cargar(modo, f"n{int(i)}")
            for lec in LECTURAS:
                cols = lectura(d, lec, excluir=int(i) if lec == "amplia" else None)
                reps = reps_cache.get((modo, lec)) or replicas(modo, cols)
                r = contra(resultado(m, cols, f"n{int(i)}"), reps)
                u = um[f"{lec}/{modo}"]
                filas.append({"indice": int(i), "modo": modo, "lectura": lec, "umbral": u,
                              "rompe": bool(r["distancia_ref"] > u), "segundos": float(m["segundos"]),
                              "fuera_spikes_por_ensayo": float(m["fuera"].mean()),
                              **{k: v for k, v in r.items() if k.startswith(("distancia_ref", "z_"))}})
    df = pd.DataFrame(filas).merge(p, on="indice")
    df.to_csv(DIR_F3 / "piloto_resultados.csv", index=False)

    res = {}
    comp = df[(df.modo == "completo")]
    piv = comp.pivot_table(index="indice", columns="lectura", values="rompe", aggfunc="first")
    res["rompen_por_lectura"] = {lec: int(piv[lec].sum()) for lec in LECTURAS}
    res["rompen_por_grupo"] = comp[comp.lectura == "actual"].groupby("grupo").rompe.sum().astype(int).to_dict()
    # MN9: veredicto GPU frente a CPU (solo veredictos; no se mezclan distancias)
    mn9 = comp[(comp.lectura == "actual") & comp.grupo.str.startswith("mn9")]
    res["mn9_veredicto_igual_que_cpu"] = int((mn9.rompe == mn9.rompe_cpu.astype(bool)).sum())
    res["mn9_desacuerdos"] = mn9[mn9.rompe != mn9.rompe_cpu.astype(bool)][
        ["indice", "grupo", "distancia_ref", "distancia_ref_cpu"]].to_dict("records")
    # filtro rápido: con la lectura actual
    a = df[df.lectura == "actual"].pivot_table(index="indice", columns="modo", values=["rompe", "distancia_ref"])
    rompe_c, rompe_r = a[("rompe", "completo")].astype(bool), a[("rompe", "rapido")].astype(bool)
    t = df[df.lectura == "actual"].groupby("modo").segundos.median()
    n = len(a)
    res["filtro_rapido"] = {
        "rompen_completo": int(rompe_c.sum()), "marcadas_rapido": int(rompe_r.sum()),
        "se_escapan": int((rompe_c & ~rompe_r).sum()),
        "falsas_alarmas_rapido": int((~rompe_c & rompe_r).sum()),
        "s_mosca_completo": float(t["completo"]), "s_mosca_rapido": float(t["rapido"]),
        "horas_solo_completo_1068": 1068 * float(t["completo"]) / 3600,
        "horas_rapido_mas_confirmacion_1068": 1068 * (float(t["rapido"]) + rompe_r.mean() * float(t["completo"])) / 3600,
    }
    # ¿se escapan con un umbral rápido más bajo? (descriptivo, no cambia la regla)
    res["filtro_rapido"]["distancia_rapido_de_las_que_rompen"] = a[("distancia_ref", "rapido")][rompe_c].round(3).tolist()
    (DIR_F3 / "piloto_resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float),
                                                encoding="utf-8")
    pd.set_option("display.width", 250)
    print(comp.pivot_table(index=["grupo", "indice"], columns="lectura", values="distancia_ref").round(2).to_string())
    print(json.dumps(res, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"base": cmd_base, "piloto": cmd_piloto}[sys.argv[1]]()
