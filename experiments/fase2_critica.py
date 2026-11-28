"""Fase 2: buscar la(s) neurona(s) crítica(s) del punto de Teseo.

En el barrido (orden aleatorio, nivel (c) tasa_filtrada_tope) la distancia
salta de golpe entre dos fracciones consecutivas. Aquí se localiza el salto
neurona a neurona, en modo completo y con la misma semilla de simulación que
el barrido (mismo motor de CPU: Brian2 cpp_standalone, `fase2_teseo.mosca`).

Para cada semilla de orden:
  1. "Horquilla": primer par de prefijos (a, b] del orden con
     distancia_ref(a) ≤ 1 < distancia_ref(b). Semilla 0: (5, 11], ya medida en
     la verificación del barrido. Otras semillas: se mide en 11, 21, ... hasta
     encontrarla.
  2. Prefijos de uno en uno: a+1, ..., b-1 reemplazadas.
  3. Cada sospechosa sola (sin las demás): las de la horquilla con un salto
     ≥ 0,15 o con tasa ≥ 10 Hz (en la semilla 0, todas las de la horquilla).
  4. Quitar la crítica: las b primeras salvo la del mayor salto.

Subcomandos:
  correr    corre lo que falte (reanudable por la caché de moscas)
  analizar  tabla de pasos, perfil de las candidatas y resumen en results/fase2/critica/

Uso (en WSL): python experiments/fase2_critica.py correr --semillas 0 2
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

from fase2_barrido import activas_en_orden, decision, semilla_sim
from fase2_teseo import DIR_SAL, PRUEBAS, contra_replicas, mosca, replicas
from teseo.bateria import BATERIA, LECTURAS
from teseo.reemplazo import ModelosReemplazo, _tabla_neuronas

DIR_C = DIR_SAL / "critica"
MODO = "completo"
UMBRAL = 1.0
SALTO_MIN = 0.15
HZ_SOSPECHOSA = 10.0
PASOS_HORQUILLA = (5, 11, 21, 53, 107)  # mismos k que las fracciones 0,5 · 1 · 2 · 5 · 10 % del barrido


def nivel() -> str:
    return decision()[0]


def etiqueta_prefijo(s: int, k: int) -> str:
    # Reutiliza las moscas de verificación del barrido (aleatorio, semilla 0, modo completo).
    f = {5: "005p0", 11: "010p0", 21: "020p0", 53: "050p0"}.get(k)
    if s == 0 and f is not None:
        return f"b_{nivel()}_aleatorio_s0_f{f}_c"
    return f"crit_{nivel()}_s{s}_k{k:03d}"


class Experimento:
    def __init__(self):
        self.m = ModelosReemplazo.cargar(DIR_SAL / "modelos.npz")
        self.reps = replicas(MODO, 12)
        self._d: dict = {}

    def orden(self, s):
        return activas_en_orden(self.m, "aleatorio", s)

    def correr(self, etq, s, idx) -> dict:
        if etq not in self._d:
            res = mosca(etq, MODO, semilla_sim(s), config=self.m.configurar(nivel(), np.asarray(idx)))
            self._d[etq] = contra_replicas(res, self.reps)
        return self._d[etq]

    def prefijo(self, s, k):
        return self.correr(etiqueta_prefijo(s, k), s, self.orden(s)[:k])

    def horquilla(self, s):
        prev = 0
        for k in PASOS_HORQUILLA:
            if self.prefijo(s, k)["distancia_ref"] > UMBRAL:
                return prev, k
            prev = k
        raise RuntimeError(f"semilla {s}: no cruza hasta {PASOS_HORQUILLA[-1]}")

    def pasos(self, s):
        a, b = self.horquilla(s)
        filas = []
        for k in range(a, b + 1):
            d = self.prefijo(s, k)
            filas.append({"semilla": s, "k": k, "indice": int(self.orden(s)[k - 1]) if k else -1, **d})
        df = pd.DataFrame(filas)
        df["salto"] = df.distancia_ref.diff()
        return a, b, df

    def sospechosas(self, s, a, b, df):
        o = self.orden(s)
        pos = range(a + 1, b + 1)
        if s == 0:
            return list(pos)
        rap = df.set_index("k").salto
        return [p for p in pos if rap.get(p, 0) >= SALTO_MIN or self.m.r_media[o[p - 1]] >= HZ_SOSPECHOSA]

    def sola(self, s, p):
        i = int(self.orden(s)[p - 1])
        return self.correr(f"crit_{nivel()}_s{s}_sola{i}", s, [i])

    def sin(self, s, b, i):
        o = self.orden(s)[:b]
        return self.correr(f"crit_{nivel()}_s{s}_k{b:03d}_sin{i}", s, o[o != i])

    def todo(self, s):
        a, b, df = self.pasos(s)
        solas = []
        for p in self.sospechosas(s, a, b, df):
            i = int(self.orden(s)[p - 1])
            solas.append({"semilla": s, "posicion": p, "indice": i, **self.sola(s, p)})
        critica = int(df.loc[df.salto.idxmax(), "indice"])
        sin = {"semilla": s, "k": b, "sin_indice": critica, **self.sin(s, b, critica)}
        return a, b, df, pd.DataFrame(solas), sin, critica


# ---------------------------------------------------------------- perfil de una neurona
_CON = None


def conectividad():
    global _CON
    if _CON is None:
        from teseo.simulacion import RUTA_CON_630
        _CON = pd.read_parquet(RUTA_CON_630, columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity",
                                                       "Excitatory"])
    return _CON


def anotaciones_completas():
    from teseo.bateria import DIR_DATOS, ARCHIVO_ANOTACIONES
    cols = ["root_id", "flow", "super_class", "cell_class", "cell_sub_class", "cell_type", "hemibrain_type",
            "ito_lee_hemilineage", "top_nt", "side", "nerve"]
    a = pd.read_csv(DIR_DATOS / ARCHIVO_ANOTACIONES, sep="\t", usecols=cols, dtype={"root_id": "int64"},
                    low_memory=False)
    return a.drop_duplicates("root_id").set_index("root_id")


def saltos(origen: np.ndarray, n: int, hacia_atras=False, max_saltos=8) -> np.ndarray:
    """Distancia en sinapsis (n.º de saltos) desde el conjunto `origen` a cada neurona."""
    c = conectividad()
    pre, post = c.Presynaptic_Index.values, c.Postsynaptic_Index.values
    if hacia_atras:
        pre, post = post, pre
    dist = np.full(n, -1, dtype=np.int16)
    dist[origen] = 0
    frente = np.zeros(n, bool)
    frente[origen] = True
    for h in range(1, max_saltos + 1):
        nuevos = np.unique(post[frente[pre]])
        nuevos = nuevos[dist[nuevos] < 0]
        if not len(nuevos):
            break
        dist[nuevos] = h
        frente[:] = False
        frente[nuevos] = True
    return dist


def perfiles(indices, m, an, tabla) -> pd.DataFrame:
    c = conectividad()
    ids = tabla.flywire_id.values
    a_idx = {fid: i for i, fid in enumerate(ids)}
    n = len(ids)
    reg = np.load(DIR_SAL / "registro_s0.npz", allow_pickle=True)  # original, modo completo, 32 condiciones
    R = reg["R"]
    prueba_de = np.array([str(cn).split("@")[0] for cn in reg["condiciones"]])
    # Saltos desde el estímulo de cada prueba y hasta sus lecturas
    desde, hasta = {}, {}
    for p in BATERIA:
        est = np.array([a_idx[x] for x in (*p.estimulo, *p.fijo) if x in a_idx])
        lec = np.array([a_idx[LECTURAS[x]] for x in p.lecturas if LECTURAS[x] in a_idx])
        desde[p.nombre] = saltos(est, n)
        hasta[p.nombre] = saltos(lec, n, hacia_atras=True)
    filas = []
    for i in indices:
        fid = int(ids[i])
        x = an.loc[fid] if fid in an.index else pd.Series(dtype=object)
        ent, sal = c[c.Postsynaptic_Index == i], c[c.Presynaptic_Index == i]
        signo = sal.Excitatory.mean() if len(sal) else np.nan

        def socios(df, col):
            g = df.groupby(col).Connectivity.sum().sort_values(ascending=False).head(4)
            out = []
            for j, w in g.items():
                fj = int(ids[j])
                tipo = an.cell_type.get(fj, "") if fj in an.index else ""
                tipo = tipo if isinstance(tipo, str) and tipo else (an.super_class.get(fj, "?") if fj in an.index else "?")
                out.append(f"{tipo}×{w}")
            return "; ".join(out)

        fila = {"indice": int(i), "flywire_id": fid,
                **{k: (x.get(k) if isinstance(x.get(k), str) else "") for k in
                   ("flow", "super_class", "cell_class", "cell_sub_class", "cell_type", "hemibrain_type",
                    "ito_lee_hemilineage", "top_nt", "side", "nerve")},
                "tasa_media_hz": round(float(m.r_media[i]), 2), "tasa_max_hz": round(float(m.r_max[i]), 2),
                "r2_ajuste": round(float(m.r2_tasa_tope[i]), 3),
                "presinapticas": ent.Presynaptic_Index.nunique(), "sinapsis_entrada": int(ent.Connectivity.sum()),
                "postsinapticas": sal.Postsynaptic_Index.nunique(), "sinapsis_salida": int(sal.Connectivity.sum()),
                "fraccion_salidas_excitatorias": round(float(signo), 2) if np.isfinite(signo) else np.nan,
                "principales_entradas": socios(ent, "Presynaptic_Index"),
                "principales_salidas": socios(sal, "Postsynaptic_Index")}
        for p in PRUEBAS:
            fila[f"hz_{p}"] = round(float(R[prueba_de == p, i].mean()), 2)
            fila[f"saltos_desde_estimulo_{p}"] = int(desde[p][i])
            fila[f"saltos_hasta_lectura_{p}"] = int(hasta[p][i])
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- subcomandos
def cmd_correr(args):
    e = Experimento()
    t0 = time.perf_counter()
    for s in args.semillas:
        a, b, df, solas, sin, crit = e.todo(s)
        print(f"=== semilla {s}: horquilla ({a}, {b}], crítica (mayor salto) = {crit} "
              f"· {(time.perf_counter() - t0) / 3600:.2f} h", flush=True)


def cmd_analizar(args):
    e = Experimento()
    tabla = _tabla_neuronas()
    pasos, solas, sins, resumen = [], [], [], {}
    for s in args.semillas:
        a, b, df, so, sin, crit = e.todo(s)
        pasos.append(df)
        solas.append(so)
        sins.append(sin)
        resumen[f"semilla_{s}"] = {"horquilla": [a, b], "critica_indice": crit,
                                   "critica_flywire_id": int(tabla.flywire_id.iloc[crit])}
    pasos, solas, sins = pd.concat(pasos), pd.concat(solas), pd.DataFrame(sins)
    an = anotaciones_completas()
    cand = sorted(set(pasos.indice[pasos.indice >= 0]) | set(solas.indice))
    perf = perfiles(cand, e.m, an, tabla)
    DIR_C.mkdir(parents=True, exist_ok=True)
    cols = ["distancia_ref", "distancia_z", "pearson", *[f"z_{p}" for p in PRUEBAS]]
    pasos[["semilla", "k", "indice", "salto", *cols]].to_csv(DIR_C / "pasos.csv", index=False)
    solas[["semilla", "posicion", "indice", *cols]].to_csv(DIR_C / "solas.csv", index=False)
    sins[["semilla", "k", "sin_indice", *cols]].to_csv(DIR_C / "sin_critica.csv", index=False)
    perf.to_csv(DIR_C / "perfiles.csv", index=False)
    (DIR_C / "resumen.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(pasos[["semilla", "k", "indice", "salto", *cols]].round(2).to_string(index=False))
    print(solas[["semilla", "posicion", "indice", *cols]].round(2).to_string(index=False))
    print(sins[["semilla", "k", "sin_indice", *cols]].round(2).to_string(index=False))
    print(perf.T.to_string())
    print(json.dumps(resumen, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre, f in (("correr", cmd_correr), ("analizar", cmd_analizar)):
        p = sub.add_parser(nombre)
        p.add_argument("--semillas", type=int, nargs="+", default=[0, 2])
        p.set_defaults(f=f)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
