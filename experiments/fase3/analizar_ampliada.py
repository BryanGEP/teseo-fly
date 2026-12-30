"""Fase 3, batería ampliada: líneas base, umbrales, moscas nulas y piloto (venv de CPU).

Reglas: ver notes/fase3.md, "Batería ampliada". Resumen:
  - "original" = las 32 condiciones de la Fase 2 (sublectura); "ampliada" = las 48.
  - lecturas: actual, sin_mn9, amplia (activas en alguna original completa).
  - circuitos (lectura actual, batería ampliada): gusto, antena, escape, retroceso.
  - distancia = mediana de distancia_ref contra las 12 réplicas; línea base de
    cada réplica = mediana contra las otras 11.
  - umbral original/actual = 1,0 si el máximo de su línea base está en
    [0,80; 1,00] (si no, "seguir": false). Los demás: máximo + 0,11.
  - nulas: tasa de falsas alarmas; si en alguna batería y lectura pasa del 5 %,
    "seguir": false.

Subcomandos: base | nulas | piloto | control | recorte

control: las 10 presinápticas de MN9 con copias de la Fase 2 (n<i>_f2) y
  reajustadas (n<i>), misma semilla. Franja 0,9–1,1 en la batería original:
  fuera de la franja en los dos ajustes, el veredicto debe coincidir; dentro en
  alguno, se repite con 2 semillas nuevas en los dos (extra.csv) y se comparan
  las medias de las 3 corridas.
recorte: cada mosca del piloto, completa contra "recortada" (condiciones
  omitidas reemplazadas por su nula de relleno, asignada al azar con semilla
  20261231). Franja = umbral ± 0,1. Sesgo sistemático = IC 95 % de la diferencia
  media excluye 0 y |media| > 0,02. Además cuenta si la copia dispara en alguna
  condición omitida.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments" / "fase3"))

import numpy as np
import pandas as pd

import analizar as an
from teseo.bateria import BATERIA, CIRCUITOS, ResultadoBateria
from teseo.identidad import comparar

DIR_A = RAIZ / "results" / "fase3" / "ampliada"
an.DIR_F3 = DIR_A
N_REP = 12
MARGEN = 0.11
TOPE_FALSAS = 0.05
BATERIAS = ("original", "ampliada")
LECTURAS = ("actual", "sin_mn9", "amplia")
PRUEBAS_ORIG = tuple(p.nombre for p in BATERIA)


def conds():
    return [str(c) for c in np.load(DIR_A / "entradas.npz")["condiciones"]]


def idx_conds(nombre: str) -> np.ndarray:
    cs = conds()
    pref = lambda c: c.split("@")[0]
    if nombre == "ampliada":
        return np.arange(len(cs))
    if nombre == "original":
        return np.array([i for i, c in enumerate(cs) if pref(c) in PRUEBAS_ORIG])
    return np.array([i for i, c in enumerate(cs) if pref(c) in CIRCUITOS[nombre]])


def sub(r: ResultadoBateria, ic) -> ResultadoBateria:
    return ResultadoBateria(r.tasas[ic], [r.condiciones[i] for i in ic], r.salidas, r.etiqueta, r.meta)


def combos():
    """(clave, conjunto de condiciones, lectura)"""
    out = [(f"{b}/{l}", b, l) for b in BATERIAS for l in LECTURAS]
    out += [(f"circuito_{c}", c, "actual") for c in CIRCUITOS]
    return out


def cargar_res(etq, cols):
    return an.resultado(an.cargar("completo", etq), cols, etq)


def reps_por_lectura(d, excluir=None):
    return {l: [cargar_res(f"original_s{k}", an.lectura(d, l, excluir if l == "amplia" else None))
                for k in range(1, N_REP + 1)] for l in LECTURAS}


def distancias(res_por_lectura: dict, reps: dict) -> dict:
    """Mediana de distancia_ref (y z por prueba) contra las réplicas, para cada combinación."""
    out = {}
    for clave, conj, lec in combos():
        ic = idx_conds(conj)
        r = sub(res_por_lectura[lec], ic)
        filas = [comparar(sub(x, ic), r, clasificar=False) for x in reps[lec] if x.etiqueta != r.etiqueta]
        med = pd.DataFrame(filas).median(numeric_only=True)
        out[clave] = float(med["distancia_ref"])
        if clave == "ampliada/actual":
            out.update({k: float(v) for k, v in med.items() if k.startswith("z_")})
    return out


def cmd_base():
    d = dict(np.load(DIR_A / "entradas.npz"))
    act = set(d["idx_salidas"].tolist())
    for k in range(N_REP + 1):
        act |= set(an.cargar("completo", "referencia" if k == 0 else f"original_s{k}")["idx"].tolist())
    np.save(DIR_A / "activas_ref.npy", np.array(sorted(act), dtype=np.int64))
    reps = reps_por_lectura(d)
    filas = []
    for k in range(0, N_REP + 1):
        etq = "referencia" if k == 0 else f"original_s{k}"
        res = {l: cargar_res(etq, an.lectura(d, l)) for l in LECTURAS}
        filas.append({"replica": etq, **distancias(res, reps)})
    df = pd.DataFrame(filas)
    df.to_csv(DIR_A / "linea_base.csv", index=False)
    b = df[df.replica != "referencia"]
    out = {"n_activas_ref": len(act), "lineas_base": {}, "umbrales": {}}
    for clave, _, _ in combos():
        mx = float(b[clave].max())
        out["lineas_base"][clave] = {"min": float(b[clave].min()), "mediana": float(b[clave].median()), "max": mx}
        if clave == "original/actual":
            ok = an.RANGO_OK[0] <= mx <= an.RANGO_OK[1]
            out["umbrales"][clave] = an.UMBRAL
            out["seguir"] = bool(ok)
            out["motivo"] = f"original/actual: máximo {mx:.3f} " + ("dentro" if ok else "FUERA") + f" de {list(an.RANGO_OK)}"
        else:
            out["umbrales"][clave] = round(mx + MARGEN, 3)
    (DIR_A / "umbrales.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_nulas():
    d = dict(np.load(DIR_A / "entradas.npz"))
    um = json.loads((DIR_A / "umbrales.json").read_text(encoding="utf-8"))
    reps = reps_por_lectura(d)
    filas = []
    for ruta in sorted((DIR_A / "moscas" / "completo").glob("nula_*.npz")):
        etq = ruta.stem
        res = {l: cargar_res(etq, an.lectura(d, l)) for l in LECTURAS}
        filas.append({"nula": etq, **distancias(res, reps)})
    df = pd.DataFrame(filas)
    df.to_csv(DIR_A / "nulas.csv", index=False)
    out = {"n_nulas": len(df), "falsas_alarmas": {}, "max_distancia": {}}
    for clave, _, _ in combos():
        u = um["umbrales"][clave]
        out["falsas_alarmas"][clave] = {"n": int((df[clave] > u).sum()), "fraccion": float((df[clave] > u).mean()),
                                        "umbral": u}
        out["max_distancia"][clave] = float(df[clave].max())
    malas = [k for k in out["falsas_alarmas"] if "/" in k and out["falsas_alarmas"][k]["fraccion"] > TOPE_FALSAS]
    out["seguir"] = not malas
    out["combinaciones_sobre_5_por_ciento"] = malas
    (DIR_A / "nulas.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_piloto():
    d = dict(np.load(DIR_A / "entradas.npz"))
    um = json.loads((DIR_A / "umbrales.json").read_text(encoding="utf-8"))["umbrales"]
    p = pd.read_csv(DIR_A / "piloto.csv")
    reps_base = reps_por_lectura(d)
    filas = []
    for i in p.indice:
        m = an.cargar("completo", f"n{int(i)}")
        res = {l: an.resultado(m, an.lectura(d, l, int(i) if l == "amplia" else None), f"n{int(i)}") for l in LECTURAS}
        reps = dict(reps_base)
        reps["amplia"] = reps_por_lectura(d, int(i))["amplia"]
        dist = distancias(res, reps)
        fila = {"indice": int(i), "segundos": float(m["segundos"]), **dist}
        for clave, _, _ in combos():
            fila[f"rompe_{clave}"] = bool(dist[clave] > um[clave])
        filas.append(fila)
    df = pd.DataFrame(filas).merge(p, on="indice")
    # veredicto del piloto anterior (GPU, batería original, sus propias réplicas): solo veredictos
    v1 = pd.read_csv(RAIZ / "results" / "fase3" / "piloto_resultados.csv")
    v1 = v1[(v1.modo == "completo") & (v1.lectura == "actual")].set_index("indice")
    df["rompe_piloto_v1"] = df.indice.map(v1.rompe)
    df.to_csv(DIR_A / "piloto_resultados.csv", index=False)
    circ = [f"circuito_{c}" for c in CIRCUITOS]
    out = {
        "n": len(df),
        "rompen": {k: int(df[f"rompe_{k}"].sum()) for k, _, _ in combos()},
        "rompen_por_grupo_ampliada_actual": df.groupby("grupo")["rompe_ampliada/actual"].sum().astype(int).to_dict(),
        "original_actual_igual_que_piloto_v1": int((df["rompe_original/actual"] == df.rompe_piloto_v1).sum()),
        "desacuerdos_con_piloto_v1": df[df.rompe_piloto_v1.notna() & (df["rompe_original/actual"] != df.rompe_piloto_v1)][
            ["indice", "grupo", "original/actual"]].to_dict("records"),
        "por_neurona_que_rompe_algo": df[df[[f"rompe_{k}" for k, _, _ in combos()]].any(axis=1)][
            ["indice", "grupo", "original/actual", "ampliada/actual"] + circ +
            [f"rompe_{c}" for c in circ]].round(3).to_dict("records"),
        "s_mosca_mediana": float(df.segundos.median()),
    }
    (DIR_A / "piloto_resumen.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                               encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df[["grupo", "indice", "original/actual", "ampliada/actual"] + circ].round(2).to_string(index=False))
    print(json.dumps(out, indent=2, ensure_ascii=False, default=float))


FRANJA = 0.1
SEMILLA_RELLENO = 20261231


def dist_original(etq, d, reps):
    res = {l: cargar_res(etq, an.lectura(d, l)) for l in ("actual",)}
    ic = idx_conds("original")
    r = sub(res["actual"], ic)
    filas = [comparar(sub(x, ic), r, clasificar=False) for x in reps["actual"]]
    return float(pd.DataFrame(filas).median(numeric_only=True)["distancia_ref"])


def cmd_control():
    d = dict(np.load(DIR_A / "entradas.npz"))
    reps = {"actual": [cargar_res(f"original_s{k}", an.lectura(d, "actual")) for k in range(1, N_REP + 1)]}
    p = pd.read_csv(DIR_A / "piloto.csv")
    mn9 = p[p.grupo.str.startswith("mn9")].indice.astype(int)
    filas, extra = [], []
    for i in mn9:
        fila = {"indice": i}
        for fuente, suf in (("reajuste", ""), ("fase2", "_f2")):
            corr = [f"n{i}{suf}"] + [f"n{i}{suf}_s{j}" for j in (1, 2)]
            vals = [dist_original(e, d, reps) for e in corr if (DIR_A / "moscas" / "completo" / f"{e}.npz").exists()]
            fila[f"{fuente}_primera"] = vals[0]
            fila[f"{fuente}_n"] = len(vals)
            fila[f"{fuente}_media"] = float(np.mean(vals))
        en_franja = any(abs(fila[f"{f}_primera"] - an.UMBRAL) <= FRANJA for f in ("reajuste", "fase2"))
        fila["en_franja"] = en_franja
        if en_franja:
            extra += [{"indice": i, "fuente": f, "j": j} for f in ("reajuste", "fase2") for j in (1, 2)]
            fila["veredicto_reajuste"] = fila["reajuste_media"] > an.UMBRAL
            fila["veredicto_fase2"] = fila["fase2_media"] > an.UMBRAL
            fila["completas"] = fila["reajuste_n"] == 3 and fila["fase2_n"] == 3
        else:
            fila["veredicto_reajuste"] = fila["reajuste_primera"] > an.UMBRAL
            fila["veredicto_fase2"] = fila["fase2_primera"] > an.UMBRAL
            fila["completas"] = True
        fila["coinciden"] = fila["veredicto_reajuste"] == fila["veredicto_fase2"]
        filas.append(fila)
    df = pd.DataFrame(filas)
    df.to_csv(DIR_A / "control_copias.csv", index=False)
    pd.DataFrame(extra, columns=["indice", "fuente", "j"]).to_csv(DIR_A / "extra.csv", index=False)
    out = {"n": len(df), "fuera_de_franja": int((~df.en_franja).sum()),
           "fuera_de_franja_coinciden": int(df[~df.en_franja].coinciden.sum()),
           "en_franja": int(df.en_franja.sum()), "en_franja_completas": bool(df[df.en_franja].completas.all()),
           "en_franja_coinciden": int(df[df.en_franja].coinciden.sum()),
           "sensibilidad_al_ajuste": df[df.en_franja & df.completas & ~df.coinciden].indice.tolist(),
           "falla_fuera_de_franja": df[~df.en_franja & ~df.coinciden].indice.tolist()}
    (DIR_A / "control_copias.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.round(3).to_string(index=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


def condiciones_a_simular(regla="registro_o_copia"):
    """keep[c, i] (C, N): la original dispara en el registro o la copia reajustada dispararía."""
    reg = dict(np.load(DIR_A / "registro.npz"))
    rj = dict(np.load(DIR_A / "reajuste.npz"))
    R, E = reg["R"], reg["E"]
    pred = np.minimum(rj["r_max"], np.maximum(0, rj["g"] * E + rj["b"]))
    keep = (R > 0) | (pred > 0)
    if regla == "ampliada_gpu":
        for k in range(N_REP + 1):
            m = an.cargar("completo", "referencia" if k == 0 else f"original_s{k}")
            keep[:, m["idx"]] |= m["cuentas"].sum(1) > 0
    return keep


def cmd_recorte():
    regla = sys.argv[2] if len(sys.argv) > 2 else "registro_o_copia"
    d = dict(np.load(DIR_A / "entradas.npz"))
    um = json.loads((DIR_A / "umbrales.json").read_text(encoding="utf-8"))["umbrales"]
    keep = condiciones_a_simular(regla)
    p = pd.read_csv(DIR_A / "piloto.csv")
    rellenos = sorted((DIR_A / "moscas" / "completo").glob("relleno_*.npz"))
    asign = np.random.default_rng(SEMILLA_RELLENO).integers(0, len(rellenos), len(p))
    cols = an.lectura(d, "actual")
    reps = [cargar_res(f"original_s{k}", cols) for k in range(1, N_REP + 1)]
    claves = [("original/actual", "original"), ("ampliada/actual", "ampliada")] + \
             [(f"circuito_{c}", c) for c in CIRCUITOS]
    filas = []
    for (i, grupo), a_r in zip(p[["indice", "grupo"]].itertuples(index=False), asign):
        i = int(i)
        m = an.cargar("completo", f"n{i}")
        full = an.resultado(m, cols, f"n{i}")
        rel = an.resultado(dict(np.load(rellenos[a_r])), cols, "relleno")
        omit = ~keep[:, i]
        rec = ResultadoBateria(np.where(omit[:, None, None], rel.tasas, full.tasas), full.condiciones,
                               full.salidas, f"n{i}_rec", full.meta)
        pos = int(np.flatnonzero(m["idx"] == i)[0])
        spk_omit = int(m["cuentas"][omit][:, :, pos].sum())
        fila = {"indice": i, "grupo": grupo, "relleno": rellenos[a_r].stem, "n_omitidas": int(omit.sum()),
                "spikes_copia_en_omitidas": spk_omit}
        for clave, conj in claves:
            ic = idx_conds(conj)
            dd = {}
            for nombre, r in (("completa", full), ("recortada", rec)):
                f = [comparar(sub(x, ic), sub(r, ic), clasificar=False) for x in reps]
                dd[nombre] = float(pd.DataFrame(f).median(numeric_only=True)["distancia_ref"])
            u = um[clave]
            fila[f"{clave}|completa"], fila[f"{clave}|recortada"] = dd["completa"], dd["recortada"]
            fila[f"{clave}|dif"] = dd["recortada"] - dd["completa"]
            fuera = abs(dd["completa"] - u) > FRANJA and abs(dd["recortada"] - u) > FRANJA
            fila[f"{clave}|cambia_fuera_franja"] = fuera and ((dd["completa"] > u) != (dd["recortada"] > u))
            fila[f"{clave}|cambia"] = (dd["completa"] > u) != (dd["recortada"] > u)
        filas.append(fila)
    df = pd.DataFrame(filas)
    df.to_csv(DIR_A / f"recorte_{regla}.csv", index=False)
    out = {"regla": regla, "n": len(df), "rellenos": len(rellenos),
           "moscas_por_relleno": pd.Series(asign).value_counts().describe()[["min", "max", "mean"]].to_dict(),
           "condiciones_omitidas_mediana": float(df.n_omitidas.median()),
           "moscas_con_spikes_de_la_copia_en_omitidas": int((df.spikes_copia_en_omitidas > 0).sum()),
           "por_clave": {}}
    for clave, _ in claves:
        x = df[f"{clave}|dif"].to_numpy()
        ee = x.std(ddof=1) / np.sqrt(len(x))
        ic = [float(x.mean() - 2.0 * ee), float(x.mean() + 2.0 * ee)]   # t(59) 0,975 = 2,00
        out["por_clave"][clave] = {
            "dif_media": float(x.mean()), "ic95": ic, "dif_max_abs": float(np.abs(x).max()),
            "veredictos_que_cambian": int(df[f"{clave}|cambia"].sum()),
            "cambian_fuera_de_franja": int(df[f"{clave}|cambia_fuera_franja"].sum()),
            "sesgo_sistematico": bool((ic[0] > 0 or ic[1] < 0) and abs(x.mean()) > 0.02)}
    reglas = [out["por_clave"][k] for k in ("original/actual", "ampliada/actual")]
    out["recorte_valido"] = bool(all(r["cambian_fuera_de_franja"] == 0 and not r["sesgo_sistematico"] for r in reglas)
                                 and out["moscas_con_spikes_de_la_copia_en_omitidas"] == 0)
    (DIR_A / f"recorte_{regla}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    {"base": cmd_base, "nulas": cmd_nulas, "piloto": cmd_piloto, "control": cmd_control,
     "recorte": cmd_recorte}[sys.argv[1]]()
