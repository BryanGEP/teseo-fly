"""Batería de comportamientos de referencia: qué tiene que seguir haciendo "la mosca".

Cada prueba es un circuito sensoriomotor descrito por Shiu et al. (2024):
un grupo de neuronas sensoriales estimulado a varias frecuencias (curva
dosis-respuesta), opcionalmente con un segundo grupo a tasa fija, y un conjunto
de neuronas de salida que se miden.

Neuronas de salida (para TODAS las pruebas):
  * todas las neuronas `descending` y `motor` de las anotaciones de FlyWire
    (Schlegel et al. 2024) cuyo ID existe en la versión 630 del modelo, y
  * las lecturas nombradas del paper (MN9 ×2, aBN1, aDN1, aDN2), aunque no
    sean motoras ni descendentes.

La huella de una mosca es el vector de tasas medias de todas las salidas en
todas las condiciones (ver `teseo.identidad`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from . import DIR_DATOS
from . import neuronas as N

ARCHIVO_ANOTACIONES = "Supplemental_file1_neuron_annotations.tsv"

LECTURAS = {
    "MN9": N.MN9,
    "MN9_contra": N.MN9_CONTRALATERAL,
    "aBN1": N.ABN1,
    "aDN1": N.ADN1,
    "aDN2": N.ADN2,
}


@dataclass(frozen=True)
class Prueba:
    nombre: str
    descripcion: str
    estimulo: tuple            # neuronas estimuladas a frecuencia variable
    freqs: tuple               # Hz
    lecturas: tuple            # nombres de LECTURAS para la curva dosis-respuesta
    fijo: tuple = ()           # neuronas a tasa fija (p. ej. azúcar en la prueba de amargo)
    tasa_fija: float = 0.0     # Hz

    def condiciones(self):
        """[(nombre_condición, {flywire_id: Hz})] de esta prueba."""
        out = []
        for f in self.freqs:
            tasas = {n: float(f) for n in self.estimulo}
            tasas.update({n: self.tasa_fija for n in self.fijo})
            out.append((f"{self.nombre}@{f}Hz", tasas))
        return out


BATERIA = (
    Prueba("azucar", "GRN de azúcar → MN9 (extensión de probóscide; Fig. 1)",
           tuple(N.AZUCAR_DER), (20, 40, 60, 80, 100, 150, 200), ("MN9", "MN9_contra")),
    Prueba("amargo", "GRN de amargo inhiben la respuesta de MN9 al azúcar (azúcar fijo a 100 Hz; Fig. 3A)",
           tuple(N.AMARGO_DER), (0, 20, 40, 80, 120, 160, 200), ("MN9", "MN9_contra"),
           fijo=tuple(N.AZUCAR_DER), tasa_fija=100.0),
    Prueba("agua", "GRN de agua → MN9 (Fig. 4)",
           tuple(N.AGUA_DER), (40, 80, 120, 160, 200, 260), ("MN9", "MN9_contra")),
    Prueba("jo_ce", "JON-CE → aBN1 (aseo de antena; Fig. 5G)",
           tuple(N.JON_CE), (40, 80, 120, 160, 200, 220), ("aBN1", "aDN1", "aDN2")),
    Prueba("jo_todas", "Todas las JON → descendentes aDN1/aDN2 (aseo de antena; Fig. 5B-D)",
           tuple(N.JON_TODAS), (40, 80, 120, 160, 200, 220), ("aDN1", "aDN2", "aBN1")),
)


# ---- Batería ampliada (Fase 3; ver notes/fase3.md). La original queda intacta.
# Se agregan solo pruebas con respaldo en la literatura que el modelo original
# reproduce (results/fase3/candidatas.json). 4 niveles por prueba, elegidos por
# costo y por el rango de respuesta de la mosca original, antes de simular reemplazos.
# En las visuales se estimulan directamente las neuronas LC/LPLC, no los ojos.
LECTURAS_AMPLIADA = {
    "GF_der": N.GF_DER, "GF_izq": N.GF_IZQ,
    "MDN_der_1": N.MDN_DER[0], "MDN_der_2": N.MDN_DER[1],
    "MDN_izq_1": N.MDN_IZQ[0], "MDN_izq_2": N.MDN_IZQ[1],
}

PRUEBAS_NUEVAS = (
    Prueba("lplc2", "LPLC2 derechas → fibra gigante (escape; Ache et al. 2019)",
           tuple(N.LPLC2_DER), (40, 80, 120, 200), ("GF_der", "GF_izq")),
    Prueba("lc4", "LC4 derechas → fibra gigante (escape; von Reyn et al. 2017, Ache et al. 2019)",
           tuple(N.LC4_DER), (40, 80, 120, 200), ("GF_der", "GF_izq")),
    Prueba("lc16", "LC16 derechas → MDN (retroceso; Sen et al. 2017)",
           tuple(N.LC16_DER), (80, 120, 160, 200), ("MDN_der_1", "MDN_der_2", "MDN_izq_1", "MDN_izq_2")),
    Prueba("ir94e", "GRN Ir94e inhiben la respuesta de MN9 al azúcar (azúcar fijo a 100 Hz; Shiu et al. 2024, Fig. 3B/3D)",
           tuple(N.IR94E_DER), (40, 80, 120, 160), ("MN9", "MN9_contra"),
           fijo=tuple(N.AZUCAR_DER), tasa_fija=100.0),
)

BATERIA_AMPLIADA = BATERIA + PRUEBAS_NUEVAS

# Circuitos para reportar por separado (Fase 3).
CIRCUITOS = {
    "gusto": ("azucar", "amargo", "agua", "ir94e"),
    "antena": ("jo_ce", "jo_todas"),
    "escape": ("lplc2", "lc4"),
    "retroceso": ("lc16",),
}


def condiciones(bateria=BATERIA):
    return [c for p in bateria for c in p.condiciones()]


def candidatos(bateria=BATERIA):
    """Todas las neuronas que alguna condición estimula (para compilar una vez)."""
    return list(dict.fromkeys(n for p in bateria for n in (*p.estimulo, *p.fijo)))


@lru_cache(maxsize=1)
def anotaciones() -> pd.DataFrame:
    ruta = DIR_DATOS / ARCHIVO_ANOTACIONES
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Ejecuta: python data/descargar_datos.py")
    cols = ["root_id", "super_class", "cell_class", "cell_type", "side"]
    return pd.read_csv(ruta, sep="\t", usecols=cols, dtype={"root_id": "int64"}, low_memory=False)


@lru_cache(maxsize=1)
def salidas() -> pd.DataFrame:
    """Neuronas de salida medidas: flywire_id, clase, tipo, lado, nombre (si es lectura)."""
    from .simulacion import RUTA_COMP_630

    ids_630 = set(pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64"))
    a = anotaciones()
    s = a[a.super_class.isin(["descending", "motor"]) & a.root_id.isin(ids_630)]
    s = s.rename(columns={"root_id": "flywire_id", "super_class": "clase", "cell_type": "tipo", "side": "lado"})
    s = s[["flywire_id", "clase", "tipo", "lado"]].copy()
    nombres = {v: k for k, v in LECTURAS.items()}
    faltan = [i for i in LECTURAS.values() if i not in set(s.flywire_id)]
    extra = a[a.root_id.isin(faltan)].set_index("root_id")
    filas = [{"flywire_id": i, "clase": extra.super_class.get(i, "sin_anotar") if i in extra.index else "sin_anotar",
              "tipo": extra.cell_type.get(i, "") if i in extra.index else "", "lado": ""} for i in faltan]
    s = pd.concat([s, pd.DataFrame(filas)], ignore_index=True)
    s["nombre"] = s.flywire_id.map(nombres).fillna("")
    return s.sort_values(["clase", "flywire_id"]).reset_index(drop=True)


@dataclass
class ResultadoBateria:
    """Tasas por ensayo de todas las salidas en todas las condiciones.

    tasas[c, k, j] = tasa [Hz] de la salida j en el ensayo k de la condición c.
    """
    tasas: np.ndarray
    condiciones: list
    salidas: np.ndarray        # flywire_id de cada columna
    etiqueta: str = ""
    meta: dict = field(default_factory=dict)

    def huella(self) -> np.ndarray:
        """Vector (condiciones × salidas) de tasas medias entre ensayos."""
        return self.tasas.mean(axis=1).ravel()

    def guardar(self, ruta):
        np.savez_compressed(ruta, tasas=self.tasas.astype(np.float32), condiciones=np.array(self.condiciones),
                            salidas=self.salidas, etiqueta=self.etiqueta, meta=np.array([repr(self.meta)]))

    @classmethod
    def cargar(cls, ruta):
        import ast

        d = np.load(ruta, allow_pickle=False)
        return cls(d["tasas"].astype(float), list(d["condiciones"]), d["salidas"], str(d["etiqueta"]),
                   ast.literal_eval(str(d["meta"][0])))

    def curva(self, prueba: Prueba, lectura: str) -> pd.DataFrame:
        j = int(np.flatnonzero(self.salidas == {**LECTURAS, **LECTURAS_AMPLIADA}[lectura])[0])
        filas = []
        for f in prueba.freqs:
            c = self.condiciones.index(f"{prueba.nombre}@{f}Hz")
            x = self.tasas[c, :, j]
            filas.append({"prueba": prueba.nombre, "lectura": lectura, "freq": f, "media": x.mean(), "de": x.std(ddof=1)})
        return pd.DataFrame(filas)


_MOSCAS = {}


def mosca_compilada(t_run_ms: float, bateria=BATERIA, registro: bool = False, regular: bool = False):
    """Binario compilado para la batería (uno por proceso, duración de ensayo y tipo).

    registro=True compila la variante que además acumula la entrada sináptica;
    regular=True, la que admite el modo "tasa_regular" (más lenta).
    """
    from brian2 import ms

    from .motor import MoscaCompilada
    from .simulacion import parametros_shiu

    clave = (float(t_run_ms), tuple(candidatos(bateria)), registro, regular)
    if clave not in _MOSCAS:
        _MOSCAS[clave] = MoscaCompilada(candidatos(bateria), parametros_shiu(t_run=t_run_ms * ms), registro=registro,
                                        regular=regular)
    return _MOSCAS[clave]


def correr_bateria(etiqueta: str, semilla_base: int, n_run: int = 20, t_run_ms: float = 1000,
                   silenciar=(), config=None, registrar: bool = False, bateria=BATERIA, n_proc: int = 0,
                   backend: str = "auto", verbose: int = 1, isi: bool = False):
    """Corre toda la batería sobre una mosca.

    silenciar: IDs a silenciar. config: `motor.ConfigNeuronas` con reemplazos.
    registrar: si True, devuelve además (tasas, entradas) medias por condición de
    TODAS las neuronas, arreglos (C, N) en Hz y V, para ajustar los reemplazos.
    isi: con registrar, devuelve también el CV de los intervalos entre spikes de
    cada neurona (N,): promedio, sobre los ensayos con ≥ 5 spikes, del CV de los
    ISI dentro del ensayo (nan si ningún ensayo llega a 5 spikes). Devuelve
    (res, R, E, CV).

    Las semillas por ensayo son las mismas que en la Fase 1
    (`semilla_ensayo(semilla_base, condición, ensayo)`).
    """
    import time

    from .simulacion import GB_POR_PROCESO, TOPE_PROCESOS, n_proc_seguro, resolver_backend, semilla_ensayo

    if resolver_backend(backend) != "standalone":
        if config is not None or registrar:
            raise RuntimeError("Los reemplazos y el registro requieren el backend compilado (WSL/Linux con g++)")
        return _correr_bateria_runtime(etiqueta, semilla_base, n_run, t_run_ms, silenciar, bateria, n_proc, backend, verbose)

    t0 = time.perf_counter()
    from .motor import MODOS

    regular = config is not None and bool(np.any(config.modo == MODOS["tasa_regular"]))
    mosca = mosca_compilada(t_run_ms, bateria, registro=registrar, regular=regular)
    ids = salidas().flywire_id.to_numpy()
    idx_sal = np.array([mosca.fly2i[int(i)] for i in ids])
    conds = condiciones(bateria)
    trabajos = []
    for c, (nombre, tasas_hz) in enumerate(conds):
        args = mosca.preparar(tasas_hz, silenciar=silenciar, config=config)
        trabajos += [(args, semilla_ensayo(semilla_base, nombre, k), f"{etiqueta}__{c}_{k}") for k in range(n_run)]
    n_proc = n_proc or n_proc_seguro(GB_POR_PROCESO["standalone"], TOPE_PROCESOS["standalone"])
    t1 = time.perf_counter()
    res = mosca.correr_lote(trabajos, n_proc, registrar=registrar)
    pared = time.perf_counter() - t1

    t_s = t_run_ms / 1000
    N = mosca.n_neuronas
    tasas = np.zeros((len(conds), n_run, len(ids)))
    R = np.zeros((len(conds), N), dtype=np.float32) if registrar else None
    E = np.zeros((len(conds), N), dtype=np.float32) if registrar else None
    cv_suma, cv_n = (np.zeros(N), np.zeros(N)) if isi else (None, None)
    for t, r in enumerate(res):
        c, k = divmod(t, n_run)
        trenes, ent = r if registrar else (r, None)
        cuenta = np.zeros(N, dtype=np.float32)
        if trenes:
            u = np.fromiter(trenes.keys(), dtype=np.int64)
            cuenta[u] = [len(v) for v in trenes.values()]
            if isi:
                for j, v in trenes.items():
                    if len(v) >= 5:
                        d = np.diff(v)
                        cv_suma[j] += d.std() / d.mean()
                        cv_n[j] += 1
        tasas[c, k] = cuenta[idx_sal] / t_s
        if registrar:
            R[c] += cuenta / t_s / n_run
            E[c] += ent / n_run
    meta = {"semilla_base": semilla_base, "n_run": n_run, "t_run_ms": t_run_ms, "silenciar": [int(x) for x in silenciar],
            "n_reemplazadas": int(np.sum(config.modo != 0)) if config is not None else 0,
            "backend": "standalone", "n_proc": n_proc, "pared_s": round(pared, 1), "total_s": round(time.perf_counter() - t0, 1)}
    if verbose:
        print(f"    [{etiqueta}] {len(trabajos)} ensayos en {pared:.0f} s", flush=True)
    out = ResultadoBateria(tasas, [n for n, _ in conds], ids, etiqueta, meta)
    if registrar and isi:
        with np.errstate(invalid="ignore", divide="ignore"):
            return out, R, E, (cv_suma / cv_n).astype(np.float32)
    return (out, R, E) if registrar else out


def _correr_bateria_runtime(etiqueta, semilla_base, n_run, t_run_ms, silenciar, bateria, n_proc, backend, verbose):
    """Ruta sin compilador (numpy/cython): la de la Fase 1, sin reemplazos."""
    import time

    from brian2 import Hz, ms

    from .simulacion import Experimento, correr_experimentos, parametros_shiu

    ids = salidas().flywire_id.to_numpy()
    conds = condiciones(bateria)
    # Cada condición se traduce a un Experimento: el grupo más grande va en
    # neu_exc (tasa r_poi) y, si hay otro, en neu_exc2 (tasa r_poi2).
    exps = []
    for nombre, tasas_hz in conds:
        por_tasa = {}
        for n, r in tasas_hz.items():
            por_tasa.setdefault(r, []).append(n)
        grupos = sorted(por_tasa.items(), key=lambda kv: -len(kv[1]))
        if len(grupos) > 2:
            raise ValueError("Cada condición admite a lo sumo dos tasas distintas")
        (r1, g1), (r2, g2) = grupos[0], (grupos[1] if len(grupos) > 1 else (0.0, []))
        p = parametros_shiu(t_run=t_run_ms * ms, n_run=n_run, r_poi=r1 * Hz, r_poi2=r2 * Hz)
        exps.append(Experimento(nombre, g1, p, neu_exc2=g2, neu_slnc=list(silenciar)))

    t0 = time.perf_counter()
    df, pared, backend_usado = correr_experimentos(exps, semilla_base=semilla_base, n_proc=n_proc, backend=backend, verbose=verbose)
    t_s = t_run_ms / 1000
    pos = {int(i): j for j, i in enumerate(ids)}
    df = df[df.flywire_id.isin(pos)]
    tasas = np.zeros((len(conds), n_run, len(ids)))
    ci = {n: c for c, (n, _) in enumerate(conds)}
    cuenta = df.groupby(["exp_name", "trial", "flywire_id"]).size()
    for (e, k, f), v in cuenta.items():
        tasas[ci[e], int(k), pos[int(f)]] = v / t_s
    meta = {"semilla_base": semilla_base, "n_run": n_run, "t_run_ms": t_run_ms, "silenciar": [int(x) for x in silenciar],
            "backend": backend_usado, "pared_s": round(pared, 1), "total_s": round(time.perf_counter() - t0, 1)}
    return ResultadoBateria(tasas, [n for n, _ in conds], ids, etiqueta, meta)
