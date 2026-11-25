"""Métricas de "¿es la misma mosca?" entre dos resultados de la batería.

Todas comparan dos `ResultadoBateria` (A = referencia, B = candidata) sobre las
mismas condiciones y salidas. Solo se usan las *características activas*: pares
(condición, salida) con alguna tasa > 0 en A o en B. Las ~40 000
características que valen 0 en ambas no informan nada y, en la correlación,
inflarían el acuerdo de forma artificial.

1. `pearson`: correlación de Pearson entre las huellas (tasas medias).
   Mide si el *patrón* de respuestas se conserva, sin importar la escala.
2. `distancia_z`: raíz del promedio de z² por característica, con
       z = (media_A - media_B) / sqrt(var_A/n_A + var_B/n_B + piso)
   Normaliza cada diferencia por la variabilidad entre ensayos (semillas)
   de esa misma característica. Si A y B son la misma mosca, z ~ N(0, 1) y
   el valor esperado es ~1. Las varianzas se estiman con los ensayos de
   cada mosca, así que no hacen falta réplicas extra para calcularla.
   El `piso` (1 Hz² / n, la resolución de una tasa medida en 1 s) evita
   dividir por 0 en características deterministas.
   `distancia_por_prueba` calcula lo mismo dentro de cada prueba de la batería,
   y `distancia_max` toma el máximo. Así un daño concentrado en un solo
   circuito no se diluye entre las ~2 200 características de toda la batería.
   `distancia_ref` usa solo la varianza de A (la referencia) en ambos términos:
   una candidata más ruidosa no puede reducir su distancia por ser ruidosa.
3. `clasificador`: regresión logística (L2, sobre componentes principales)
   que intenta adivinar, ensayo por ensayo, si viene de A o de B. Validación
   cruzada estratificada repetida. Precisión ~0,5 = indistinguibles.

Implementado solo con numpy, para no añadir dependencias.
"""
from __future__ import annotations

import numpy as np

from .bateria import ResultadoBateria


def _alinear(a: ResultadoBateria, b: ResultadoBateria):
    if a.condiciones != b.condiciones or not np.array_equal(a.salidas, b.salidas):
        raise ValueError("Las dos moscas deben tener la misma batería y las mismas salidas")
    activas = (a.tasas.max(axis=1) > 0) | (b.tasas.max(axis=1) > 0)  # (C, J)
    return activas


def pearson(a: ResultadoBateria, b: ResultadoBateria) -> float:
    act = _alinear(a, b)
    ha, hb = a.tasas.mean(axis=1)[act], b.tasas.mean(axis=1)[act]
    return float(np.corrcoef(ha, hb)[0, 1])


def distancia_z(a: ResultadoBateria, b: ResultadoBateria, piso_hz: float | None = None, detalle: bool = False,
                solo_ref: bool = False):
    """rms z entre A y B. Con `solo_ref=True` la varianza de B se toma igual a la de A.

    Así una candidata más ruidosa que la original no "se abarata" su propia
    distancia: la pregunta pasa a ser "¿cabe la media de B en la variabilidad de A?".
    """
    act = _alinear(a, b)
    na, nb = a.tasas.shape[1], b.tasas.shape[1]
    if piso_hz is None:
        piso_hz = 1000.0 / a.meta.get("t_run_ms", 1000.0)  # 1 spike de diferencia
    ma, mb = a.tasas.mean(axis=1), b.tasas.mean(axis=1)
    va = a.tasas.var(axis=1, ddof=1)
    vb = va if solo_ref else b.tasas.var(axis=1, ddof=1)
    var = va / na + vb / nb + piso_hz**2 * (1 / na + 1 / nb) / 2
    z = (ma - mb) / np.sqrt(var)
    valor = float(np.sqrt(np.mean(z[act] ** 2)))
    if detalle:
        return valor, z, act
    return valor


def distancia_por_prueba(a: ResultadoBateria, b: ResultadoBateria, piso_hz: float | None = None) -> dict:
    """rms z dentro de cada prueba (prefijo del nombre de condición, antes de '@')."""
    _, z, act = distancia_z(a, b, piso_hz=piso_hz, detalle=True)
    pruebas = np.array([c.split("@")[0] for c in a.condiciones])
    out = {}
    for p in dict.fromkeys(pruebas):
        m = act[pruebas == p]
        zz = z[pruebas == p][m]
        out[p] = float(np.sqrt(np.mean(zz**2))) if zz.size else 0.0
    return out


def distancia_max(a: ResultadoBateria, b: ResultadoBateria, piso_hz: float | None = None) -> float:
    return max(distancia_por_prueba(a, b, piso_hz).values())


def _logistica_ridge(X, y, lam=1.0, iters=50):
    """Regresión logística con penalización L2 por IRLS (X ya incluye intercepto en la col. 0)."""
    w = np.zeros(X.shape[1])
    R = lam * np.eye(X.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + R @ w
        H = (X * (p * (1 - p))[:, None]).T @ X + R
        paso = np.linalg.solve(H + 1e-9 * np.eye(len(w)), g)
        w -= paso
        if np.abs(paso).max() < 1e-8:
            break
    return w


def clasificador(a: ResultadoBateria, b: ResultadoBateria, n_pliegues: int = 5, n_repeticiones: int = 20,
                 n_componentes: int = 10, lam: float = 1.0, semilla: int = 0) -> dict:
    """Precisión de validación cruzada para distinguir ensayos de A vs. B.

    Cada muestra es un "pseudo-ensayo": el ensayo k de todas las condiciones,
    concatenado (vector de características activas). Antes de la regresión se
    estandariza y se proyecta a `n_componentes` componentes principales; todo
    se ajusta solo con los datos de entrenamiento de cada pliegue.
    """
    act = _alinear(a, b)
    XA = a.tasas[:, :, :].transpose(1, 0, 2)[:, act]  # (n_run, n_act)
    XB = b.tasas[:, :, :].transpose(1, 0, 2)[:, act]
    X = np.vstack([XA, XB])
    y = np.r_[np.zeros(len(XA)), np.ones(len(XB))]
    rng = np.random.default_rng(semilla)
    aciertos = []
    for _ in range(n_repeticiones):
        pliegue = np.empty(len(y), dtype=int)
        for clase in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == clase))
            pliegue[idx] = np.arange(len(idx)) % n_pliegues
        correctos = 0
        for f in range(n_pliegues):
            tr, te = pliegue != f, pliegue == f
            mu, sd = X[tr].mean(0), X[tr].std(0)
            ok = sd > 0
            Ztr = (X[tr][:, ok] - mu[ok]) / sd[ok]
            Zte = (X[te][:, ok] - mu[ok]) / sd[ok]
            if Ztr.shape[1] == 0:
                pred = np.full(te.sum(), rng.integers(0, 2))
            else:
                _, _, Vt = np.linalg.svd(Ztr, full_matrices=False)
                k = min(n_componentes, Vt.shape[0], tr.sum() - 2)
                P = Vt[:k].T
                Xtr = np.c_[np.ones(tr.sum()), Ztr @ P]
                Xte = np.c_[np.ones(te.sum()), Zte @ P]
                w = _logistica_ridge(Xtr, y[tr], lam=lam)
                pred = (Xte @ w > 0).astype(float)
            correctos += (pred == y[te]).sum()
        aciertos.append(correctos / len(y))
    aciertos = np.array(aciertos)
    return {"precision": float(aciertos.mean()), "de_entre_repeticiones": float(aciertos.std()),
            "n_muestras": int(len(y)), "n_caracteristicas": int(act.sum())}


def comparar(a: ResultadoBateria, b: ResultadoBateria, clasificar: bool = True, **kw_clf) -> dict:
    por_prueba = distancia_por_prueba(a, b)
    out = {
        "pearson": pearson(a, b),
        "distancia_z": distancia_z(a, b),
        "distancia_ref": distancia_z(a, b, solo_ref=True),
        "distancia_max": max(por_prueba.values()),
        **{f"z_{p}": v for p, v in por_prueba.items()},
        "n_caracteristicas": int(_alinear(a, b).sum()),
    }
    if clasificar:
        out["clasificador"] = clasificador(a, b, **kw_clf)["precision"]
    return out
