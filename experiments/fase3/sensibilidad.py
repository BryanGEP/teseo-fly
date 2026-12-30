"""Fase 3, batería ampliada: ensayos desbocados y análisis de sensibilidad (venv de CPU).

Reglas fijadas antes de ver las nulas: notes/fase3.md, "Ensayos desbocados".

  desbocados   cuenta ensayos con total de spikes > 3 × la mediana de su condición
               en las 13 originales; por condición y por tipo de mosca; binomial
               por mosca reemplazada (Bonferroni).
  umbral_s1    línea base y umbrales quitando solo el ensayo desbocado de
               original_s1 (se reemplaza por la media de los otros 19 de esa
               condición, para conservar la forma de los arreglos; la varianza
               de esa condición baja un factor 18/19).
  recortada    todo el análisis (línea base, umbrales, nulas, piloto) con la
               media recortada al 10 % (2 ensayos más altos y 2 más bajos fuera),
               y comparación de veredictos con el análisis principal.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments" / "fase3"))

import numpy as np
import pandas as pd

import analizar_ampliada as aa
from teseo.bateria import ResultadoBateria

an = aa.an
DIR_A = aa.DIR_A
DIR_S = DIR_A / "sensibilidad"
FACTOR = 3.0
RECORTE = 2
_resultado_original = an.resultado


def moscas():
    out = {}
    for r in sorted((DIR_A / "moscas" / "completo").glob("*.npz")):
        e = r.stem
        tipo = ("original" if e == "referencia" or e.startswith("original_s") else
                "nula" if e.startswith("nula_") else "relleno" if e.startswith("relleno_") else "reemplazo")
        out[e] = tipo
    return out


def totales(etq):
    m = an.cargar("completo", etq)
    return m["cuentas"].sum(2).astype(float) + m["fuera"]  # (C, K)


def cmd_desbocados():
    DIR_S.mkdir(exist_ok=True)
    conds = aa.conds()
    ms = moscas()
    T = {e: totales(e) for e in ms}
    ref = np.concatenate([T[e] for e, t in ms.items() if t == "original"], axis=1)  # (C, 260)
    med = np.median(ref, axis=1)
    filas = []
    for e, t in ms.items():
        des = T[e] > FACTOR * med[:, None]
        for ci in np.flatnonzero(des.any(1)):
            filas.append({"mosca": e, "tipo": t, "condicion": conds[ci], "ensayos": np.flatnonzero(des[ci]).tolist(),
                          "max_veces_mediana": float(T[e][ci].max() / med[ci])})
    det = pd.DataFrame(filas, columns=["mosca", "tipo", "condicion", "ensayos", "max_veces_mediana"])
    det.to_csv(DIR_S / "desbocados.csv", index=False)
    n_ens = {t: sum(T[e].size for e, tt in ms.items() if tt == t) for t in set(ms.values())}
    n_des = {t: int(sum(len(x) for x in det[det.tipo == t].ensayos)) for t in set(ms.values())}
    por_cond = det.explode("ensayos").groupby(["condicion", "tipo"]).size().unstack(fill_value=0)
    p0 = (n_des.get("original", 0) + n_des.get("nula", 0) + n_des.get("relleno", 0)) / \
         (n_ens.get("original", 0) + n_ens.get("nula", 0) + n_ens.get("relleno", 0))
    reemp = [e for e, t in ms.items() if t == "reemplazo"]
    marcadas = []
    for e in reemp:
        n = T[e].size
        k = int((T[e] > FACTOR * med[:, None]).sum())
        cola = sum(math.comb(n, j) * p0**j * (1 - p0)**(n - j) for j in range(k, min(n, k + 60) + 1)) if k else 1.0
        if cola < 0.05 / max(len(reemp), 1):
            marcadas.append({"mosca": e, "desbocados": k, "ensayos": n, "p_binomial": cola})
    out = {"factor": FACTOR, "ensayos_por_tipo": n_ens, "desbocados_por_tipo": n_des,
           "frecuencia_referencia_p0": p0, "por_condicion": por_cond.to_dict(orient="index"),
           "reemplazos_con_mas_desbordes_bonferroni": marcadas}
    (DIR_S / "desbocados.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False, default=int))


def _comparar_umbrales(nombre):
    base = json.loads((DIR_A / "umbrales.json").read_text(encoding="utf-8"))
    nuevo = json.loads((DIR_S / nombre).read_text(encoding="utf-8"))
    return {k: {"principal": base["umbrales"][k], "sensibilidad": nuevo["umbrales"][k],
                "diferencia": round(nuevo["umbrales"][k] - base["umbrales"][k], 4)} for k in base["umbrales"]}


def _correr_como(dir_salida: Path, sub_cmds):
    """Corre subcomandos de analizar_ampliada escribiendo sus salidas en dir_salida."""
    import shutil
    dir_salida.mkdir(parents=True, exist_ok=True)
    viejo = aa.DIR_A
    # Las moscas se leen siempre de DIR_A (an.cargar usa an.DIR_F3, que no se toca).
    # En dir_salida van las salidas, copias de los archivos pequeños y archivos
    # vacíos con los nombres de las moscas, solo para que los glob de
    # analizar_ampliada encuentren las mismas moscas.
    for f in ("entradas.npz", "activas_ref.npy", "piloto.csv"):
        shutil.copy(DIR_A / f, dir_salida / f)
    marcas = dir_salida / "moscas" / "completo"
    marcas.mkdir(parents=True, exist_ok=True)
    for r in (DIR_A / "moscas" / "completo").glob("*.npz"):
        (marcas / r.name).touch()
    aa.DIR_A = dir_salida
    try:
        for c in sub_cmds:
            c()
    finally:
        aa.DIR_A = viejo


def cmd_umbral_s1():
    det = pd.read_csv(DIR_S / "desbocados.csv")
    fila = det[det.mosca == "original_s1"]
    if fila.empty:
        raise SystemExit("original_s1 no tiene ensayos desbocados con este criterio")
    conds = aa.conds()
    quitar = {(conds.index(r.condicion), int(k)) for r in fila.itertuples() for k in json.loads(r.ensayos)}

    def resultado(m, cols, etq):
        r = _resultado_original(m, cols, etq)
        if etq == "original_s1":
            t = r.tasas.copy()
            for ci, k in quitar:
                otros = np.delete(t[ci], k, axis=0)
                t[ci, k] = otros.mean(0)
            r = ResultadoBateria(t, r.condiciones, r.salidas, r.etiqueta, r.meta)
        return r

    an.resultado = resultado
    try:
        _correr_como(DIR_S / "sin_ensayo_s1", [aa.cmd_base])
    finally:
        an.resultado = _resultado_original
    out = {"quitados": sorted(quitar), "umbrales": _comparar_umbrales("sin_ensayo_s1/umbrales.json")}
    (DIR_S / "umbral_s1.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def _recortar(m, cols, etq):
    r = _resultado_original(m, cols, etq)
    t = np.sort(r.tasas, axis=1)[:, RECORTE:r.tasas.shape[1] - RECORTE]
    return ResultadoBateria(t, r.condiciones, r.salidas, r.etiqueta, r.meta)


def cmd_recortada():
    an.resultado = _recortar
    d_out = DIR_S / "recortada"
    try:
        _correr_como(d_out, [aa.cmd_base, aa.cmd_nulas, aa.cmd_piloto])
    finally:
        an.resultado = _resultado_original
    out = {"umbrales": _comparar_umbrales("recortada/umbrales.json")}
    sens = json.loads((d_out / "umbrales.json").read_text(encoding="utf-8"))
    out["seguir_umbral_original"] = sens.get("seguir")
    na, ns = (pd.read_csv(p / "nulas.csv") for p in (DIR_A, d_out))
    ua = json.loads((DIR_A / "umbrales.json").read_text(encoding="utf-8"))["umbrales"]
    pa, ps = (pd.read_csv(p / "piloto_resultados.csv") for p in (DIR_A, d_out))
    cambios = {}
    for clave, _, _ in aa.combos():
        fa_a = int((na[clave] > ua[clave]).sum())
        fa_s = int((ns[clave] > sens["umbrales"][clave]).sum())
        va, vs = pa.set_index("indice")[f"rompe_{clave}"], ps.set_index("indice")[f"rompe_{clave}"]
        dif = va.index[va != vs.reindex(va.index)].tolist()
        cambios[clave] = {"falsas_alarmas_principal": fa_a, "falsas_alarmas_recortada": fa_s,
                          "piloto_rompen_principal": int(va.sum()), "piloto_rompen_recortada": int(vs.sum()),
                          "piloto_veredictos_distintos": dif}
    out["comparacion"] = cambios
    out["algun_veredicto_cambia_en_baterias"] = any(cambios[k]["piloto_veredictos_distintos"] or
                                                    cambios[k]["falsas_alarmas_principal"] != cambios[k]["falsas_alarmas_recortada"]
                                                    for k in cambios if "/" in k)
    (DIR_S / "recortada.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False, default=int))


if __name__ == "__main__":
    {"desbocados": cmd_desbocados, "umbral_s1": cmd_umbral_s1, "recortada": cmd_recortada}[sys.argv[1]]()
