"""Pruebas de las métricas de identidad con datos sintéticos (sin simular).

    python tests/test_identidad.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from teseo.bateria import ResultadoBateria
from teseo.identidad import clasificador, distancia_max, distancia_por_prueba, distancia_z, pearson

C, J, K = 6, 200, 20  # condiciones, salidas, ensayos


def mosca(rng, medias, escala=1.0):
    # Tasas tipo Poisson (conteos en 1 s), con muchas salidas siempre en 0.
    t = rng.poisson(np.broadcast_to(medias * escala, (K, C, J)).transpose(1, 0, 2)).astype(float)
    nombres = [f"p{i // 2}@{i}Hz" for i in range(C)]  # 3 pruebas de 2 condiciones
    return ResultadoBateria(t, nombres, np.arange(J), meta={"t_run_ms": 1000})


def medias_base(rng):
    m = rng.gamma(1.0, 20.0, size=(C, J))
    m[:, rng.random(J) < 0.6] = 0.0  # 60 % de salidas inactivas
    return m


def test_misma_mosca():
    rng = np.random.default_rng(1)
    m = medias_base(rng)
    a, b = mosca(rng, m), mosca(rng, m)
    assert pearson(a, b) > 0.95
    assert 0.8 < distancia_z(a, b) < 1.2
    assert 0.3 < clasificador(a, b, n_repeticiones=10)["precision"] < 0.7


def test_mosca_distinta():
    rng = np.random.default_rng(2)
    m = medias_base(rng)
    m2 = m.copy()
    m2[:2] = 0.0  # se apagan dos condiciones completas
    a, b = mosca(rng, m), mosca(rng, m2)
    assert pearson(a, b) < 0.9
    assert distancia_z(a, b) > 3
    assert clasificador(a, b, n_repeticiones=10)["precision"] > 0.95


def test_cambio_sutil_es_gradual():
    rng = np.random.default_rng(3)
    m = medias_base(rng)
    a = mosca(rng, m)
    d = [distancia_z(a, mosca(rng, m, escala=e)) for e in (1.0, 1.05, 1.2)]
    assert d[0] < d[1] < d[2]


def test_dano_concentrado_no_se_diluye():
    rng = np.random.default_rng(4)
    m = medias_base(rng)
    m2 = m.copy()
    m2[0, :20] *= 0.5  # cambio en una sola condición de la prueba p0
    a, b = mosca(rng, m), mosca(rng, m2)
    pp = distancia_por_prueba(a, b)
    assert max(pp, key=pp.get) == "p0"
    assert distancia_max(a, b) > distancia_z(a, b)


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("ok", nombre)
