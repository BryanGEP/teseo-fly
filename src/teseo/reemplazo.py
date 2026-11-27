"""Neuronas de reemplazo: modelos simplificados ajustados a la mosca original.

Niveles (de más a menos fiel):

  a) "tasa":       Poisson con tasa max(0, g·ent + b). `ent` es la entrada
                   sináptica filtrada (ver motor.py). g y b se ajustan por neurona.
  b) "binaria":    Poisson a tasa r si ent > theta, 0 si no. r y theta se ajustan.
  c) "congelada":  Poisson a su tasa promedio en la batería, sin mirar la entrada.
  d) "silenciada": no dispara nunca.

Variantes de "tasa" (Fase 2, Paso 1 de la segunda tanda; ver notes/fase2.md):

  "tasa_tope"           tasa con tope por neurona = su tasa máxima observada.
  "tasa_filtrada"       tasa sobre v − v_0 (= g filtrada con 20 ms; ver motor.py).
  "tasa_filtrada_tope"  las dos cosas.
  "tasa_regular"        como tasa_filtrada_tope, pero con disparo más regular que
                        Poisson (renovación con tiempo muerto relativo; motor.py).

Todas usan los mismos g y b: el ajuste es sobre medias por condición, y
filtrar no cambia la media de la entrada.

Ajuste
------
Se usa el registro de la mosca original corriendo la batería
(`correr_bateria(..., registrar=True)`): para cada neurona, la tasa media y la
entrada media en cada una de las C condiciones, más el punto (0, 0) del
reposo (sin estímulo el modelo no tiene actividad espontánea). Son C + 1 puntos
por neurona:

  * tasa: regresión ReLU, y = max(0, g·x + b), por conjuntos activos
    alternados. Se ajusta una recta por mínimos cuadrados con los puntos activos
    (y > 0 o predicción > 0) y se repite 10 veces. Vectorizado sobre las neuronas.
  * binaria: escalón y = r·[x > theta]; theta es el corte entre puntos
    ordenados por x que minimiza el error cuadrático, y r la media por encima.
  * congelada: r = tasa media en las C condiciones.

Las neuronas que nunca disparan en la batería quedan, en los tres niveles, como
unidades que no disparan. Para la batería son indistinguibles de silenciadas.

Limitación conocida: el ajuste usa medias por condición, pero la neurona de
reemplazo aplica la regla a `ent(t)` instantánea (filtrada con tau = 20 ms).
Como la ReLU es convexa, las fluctuaciones de `ent` sesgan la tasa hacia
arriba cerca del umbral (desigualdad de Jensen).

Neuronas elegibles
------------------
Nunca se reemplazan las neuronas de estímulo de la batería ni las de salida
medidas (`elegibles()`). Así la batería mide siempre lo mismo y solo cambia
el "interior" del cerebro.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .motor import MODOS, ConfigNeuronas

NIVELES = ("tasa", "binaria", "congelada", "silenciada")
VARIANTES_TASA = ("tasa", "tasa_tope", "tasa_filtrada", "tasa_filtrada_tope", "tasa_regular")


@dataclass
class ModelosReemplazo:
    """Parámetros ajustados de cada neurona (arreglos de largo N, orden de Brian)."""
    g_r: np.ndarray        # Hz/V
    b_r: np.ndarray        # Hz
    r2_tasa: np.ndarray    # R² del ajuste ReLU (nan si la neurona no dispara)
    r_bin: np.ndarray      # Hz
    theta: np.ndarray      # V
    r_media: np.ndarray    # Hz
    activa: np.ndarray     # bool: disparó en alguna condición
    r_max: np.ndarray      # Hz: máxima tasa media por condición (tope de "tasa_tope")
    r2_tasa_tope: np.ndarray  # R² del ajuste ReLU con tope

    def guardar(self, ruta):
        np.savez_compressed(ruta, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def cargar(cls, ruta):
        d = np.load(ruta)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    def configurar(self, nivel: str, indices) -> ConfigNeuronas:
        """ConfigNeuronas con las neuronas `indices` (índices de Brian) reemplazadas a `nivel`."""
        n = len(self.g_r)
        c = ConfigNeuronas.original(n)
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size == 0:
            return c
        if nivel in VARIANTES_TASA:
            c.modo[idx] = MODOS[nivel if nivel == "tasa_regular" else ("tasa_filtrada" if "filtrada" in nivel else "tasa")]
            c.g_r[idx], c.b_r[idx] = self.g_r[idx], self.b_r[idx]
            if nivel.endswith("_tope") or nivel == "tasa_regular":
                c.tope[idx] = self.r_max[idx]
            return c
        if nivel not in MODOS:
            raise ValueError(f"Nivel desconocido: {nivel}")
        c.modo[idx] = MODOS[nivel]
        if nivel == "binaria":
            c.r_fija[idx], c.theta[idx] = self.r_bin[idx], self.theta[idx]
        elif nivel == "congelada":
            c.r_fija[idx] = self.r_media[idx]
        elif nivel != "silenciada":
            raise ValueError(f"Nivel desconocido: {nivel}")
        return c


def ajustar(R: np.ndarray, E: np.ndarray, iteraciones: int = 10) -> ModelosReemplazo:
    """Ajusta los tres modelos a partir de tasas R [Hz] y entradas E [V], ambas (C, N)."""
    C, N = R.shape
    X = np.vstack([np.zeros((1, N)), E]).astype(np.float64)  # + punto de reposo
    Y = np.vstack([np.zeros((1, N)), R]).astype(np.float64)
    activa = R.max(axis=0) > 0
    r_media = R.mean(axis=0).astype(np.float64)

    # --- tasa: regresión ReLU por conjuntos activos
    g = np.zeros(N)
    b = np.zeros(N)
    W = (Y > 0).astype(float)
    for _ in range(iteraciones):
        sw = W.sum(0)
        sx, sy = (W * X).sum(0), (W * Y).sum(0)
        sxx, sxy = (W * X * X).sum(0), (W * X * Y).sum(0)
        den = sw * sxx - sx**2
        ok = (sw >= 2) & (np.abs(den) > 1e-30 * np.maximum(1, sw * sxx))
        g_n = np.where(ok, (sw * sxy - sx * sy) / np.where(ok, den, 1), 0.0)
        b_n = np.where(sw > 0, (sy - g_n * sx) / np.maximum(sw, 1), 0.0)
        g, b = np.where(activa, g_n, 0.0), np.where(activa, b_n, 0.0)
        W_n = ((Y > 0) | (g * X + b > 0)).astype(float)
        if np.array_equal(W_n, W):
            break
        W = W_n
    pred = np.maximum(0, g * X + b)
    ss_res = ((Y - pred) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    r2 = np.where(activa & (ss_tot > 0), 1 - ss_res / np.where(ss_tot > 0, ss_tot, 1), np.nan)
    r_max = R.max(axis=0).astype(np.float64)
    ss_res_t = ((Y - np.minimum(pred, r_max)) ** 2).sum(0)
    r2_t = np.where(activa & (ss_tot > 0), 1 - ss_res_t / np.where(ss_tot > 0, ss_tot, 1), np.nan)

    # --- binaria: mejor escalón
    orden = np.argsort(X, axis=0, kind="stable")
    Xs = np.take_along_axis(X, orden, 0)
    Ys = np.take_along_axis(Y, orden, 0)
    P = C + 1
    suma_top = np.cumsum(Ys[::-1], axis=0)              # suma de y de los m puntos con mayor x, m = 1..P
    m = np.arange(1, P + 1)[:, None]
    sse = (Ys**2).sum(0) - suma_top**2 / m               # (P, N)
    mejor = np.argmin(sse, axis=0)                       # m - 1
    m_opt = mejor + 1
    r_bin = suma_top[mejor, np.arange(N)] / m_opt
    # theta: punto medio entre el último x "apagado" y el primero "encendido"
    i_on = P - m_opt
    x_on = Xs[i_on, np.arange(N)]
    x_off = np.where(i_on > 0, Xs[np.maximum(i_on - 1, 0), np.arange(N)], x_on - 1e-3)
    theta = (x_on + x_off) / 2
    r_bin = np.where(activa, r_bin, 0.0)

    return ModelosReemplazo(g, b, r2, r_bin, theta, r_media, activa, r_max, r2_t)


# ---------------------------------------------------------------- elegibles y órdenes
@lru_cache(maxsize=1)
def _tabla_neuronas() -> pd.DataFrame:
    """Índice de Brian, ID, grado y clase de cada neurona del modelo v630."""
    from .bateria import anotaciones
    from .simulacion import RUTA_COMP_630, RUTA_CON_630

    ids = pd.read_csv(RUTA_COMP_630, index_col=0).index.astype("int64")
    con = pd.read_parquet(RUTA_CON_630, columns=["Presynaptic_Index", "Postsynaptic_Index"])
    n = len(ids)
    grado = (np.bincount(con.Presynaptic_Index.values, minlength=n)
             + np.bincount(con.Postsynaptic_Index.values, minlength=n))
    a = anotaciones().drop_duplicates("root_id").set_index("root_id")
    clase = pd.Series(ids).map(a.super_class).fillna("sin_anotar").values
    return pd.DataFrame({"indice": np.arange(n), "flywire_id": ids, "grado": grado, "clase": clase})


@lru_cache(maxsize=1)
def elegibles() -> np.ndarray:
    """Índices de Brian de las neuronas reemplazables: todas menos estímulo y salidas."""
    from .bateria import candidatos, salidas

    t = _tabla_neuronas()
    excluir = set(candidatos()) | set(salidas().flywire_id.astype("int64"))
    return t.indice[~t.flywire_id.isin(excluir)].to_numpy()


ORDEN_CLASES = ("optic", "visual_projection", "visual_centrifugal", "sensory", "ascending", "sensory_ascending",
                "endocrine", "sin_anotar", "central")


def orden(tipo: str, semilla: int = 0) -> np.ndarray:
    """Orden de reemplazo (índices de Brian de las elegibles).

    'aleatorio'      permutación al azar (semilla).
    'hubs_primero'   de mayor a menor grado (n.º de conexiones de entrada + salida);
                     empates al azar.
    'hubs_al_final'  de menor a mayor grado.
    'por_region'     por super_class de FlyWire (aproximación a región: no hay
                     anotación de neuropilo en los datos), en el orden
                     ORDEN_CLASES; dentro de cada clase, al azar.
    """
    t = _tabla_neuronas().set_index("indice").loc[elegibles()]
    rng = np.random.default_rng(semilla)
    azar = rng.permutation(len(t))
    if tipo == "aleatorio":
        return t.index.to_numpy()[azar]
    if tipo in ("hubs_primero", "hubs_al_final"):
        signo = -1 if tipo == "hubs_primero" else 1
        o = np.lexsort((azar, signo * t.grado.to_numpy()))
        return t.index.to_numpy()[o]
    if tipo == "por_region":
        rango = {c: i for i, c in enumerate(ORDEN_CLASES)}
        r = t.clase.map(rango).fillna(len(rango)).to_numpy()
        o = np.lexsort((azar, r))
        return t.index.to_numpy()[o]
    raise ValueError(f"Orden desconocido: {tipo}")


def primeras(orden_idx: np.ndarray, fraccion: float) -> np.ndarray:
    """Las primeras round(fraccion·n) neuronas del orden."""
    return orden_idx[: int(round(fraccion * len(orden_idx)))]
