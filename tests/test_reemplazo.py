"""Pruebas del ajuste de modelos de reemplazo con datos sintéticos.

    python tests/test_reemplazo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from teseo.motor import MODOS
from teseo.reemplazo import ajustar

C = 32


def datos(rng, n=500):
    X = rng.uniform(0, 0.3, size=(C, n))          # entradas en V (0–300 mV)
    g = rng.uniform(100, 1000, n)                 # Hz/V
    b = rng.uniform(-100, 0, n)                   # Hz (≤ 0: sin actividad espontánea, como el modelo)
    return X, g, b


def test_relu_recupera_parametros():
    rng = np.random.default_rng(0)
    X, g, b = datos(rng)
    Y = np.maximum(0, g * X + b)
    m = ajustar(Y, X)
    act = m.activa
    assert act.mean() > 0.9
    assert np.allclose(m.g_r[act], g[act], rtol=1e-6)
    assert np.allclose(m.b_r[act], b[act], atol=1e-6)
    assert np.nanmin(m.r2_tasa) > 0.999


def test_relu_con_ruido():
    rng = np.random.default_rng(1)
    X, g, b = datos(rng)
    Y = np.maximum(0, g * X + b + rng.normal(0, 3, X.shape))
    m = ajustar(Y, X)
    act = m.activa & (np.maximum(0, g * X + b).max(0) > 30)
    assert np.median(np.abs(m.g_r[act] - g[act]) / g[act]) < 0.1


def test_escalon_recupera_umbral():
    rng = np.random.default_rng(2)
    X = np.sort(rng.uniform(0, 0.3, size=(C, 200)), axis=0)
    theta = rng.uniform(0.05, 0.25, 200)
    r = rng.uniform(10, 80, 200)
    Y = r * (X > theta)
    m = ajustar(Y, X)
    act = m.activa
    assert np.allclose(m.r_bin[act], r[act])
    # el umbral ajustado separa exactamente los mismos puntos
    assert np.all((X[:, act] > m.theta[act]) == (X[:, act] > theta[act]))


def test_inactivas_y_congelada():
    Y = np.zeros((C, 3))
    Y[:, 1] = 7.0
    m = ajustar(Y, np.ones((C, 3)) * 0.1)
    assert not m.activa[0] and m.r_media[0] == 0 and m.r_bin[0] == 0 and m.g_r[0] == 0 and m.b_r[0] == 0
    assert m.r_media[1] == 7.0
    c = m.configurar("congelada", [1])
    assert c.modo[1] == MODOS["congelada"] and c.r_fija[1] == 7.0 and c.modo[0] == 0


def test_variantes_tasa():
    from teseo.motor import SIN_TOPE, _compactar

    rng = np.random.default_rng(3)
    X = rng.uniform(0, 0.01, (C, 4))
    Y = np.maximum(0, 5000 * X - 10) + rng.normal(0, 1, (C, 4)).clip(0)
    m = ajustar(Y, X)
    assert np.allclose(m.r_max, Y.max(axis=0))
    assert np.all(m.r2_tasa_tope[m.activa] >= m.r2_tasa[m.activa] - 1e-12)  # el tope solo quita error
    idx = [0, 2]
    for var, interno, con_tope in (("tasa", 1, False), ("tasa_tope", 1, True),
                                   ("tasa_filtrada", 4, False), ("tasa_filtrada_tope", 4, True),
                                   ("tasa_regular", 5, True)):
        modo_i, a, b, c = _compactar(m.configurar(var, idx))
        assert np.all(modo_i[idx] == interno) and modo_i[1] == 0 and modo_i[3] == 0
        assert np.allclose(a[idx], m.g_r[idx] * 1e-3) and np.allclose(b[idx], m.b_r[idx])
        esperado = m.r_max[idx] if con_tope else np.full(len(idx), SIN_TOPE)
        assert np.allclose(c[idx], esperado)


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("ok", nombre)
