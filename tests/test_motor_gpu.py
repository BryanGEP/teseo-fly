"""Prueba del motor de prueba en GPU contra una referencia que copia el C++ de Brian2.

Caso refractario: el fallo de la primera versión del motor GPU fue sumar las
entradas que llegan a una neurona refractaria. Brian2 genera, para g y v
"unless refractory", `if(not_refractory) g += w` y `if(not_refractory) v += w_poi`,
y el umbral pone not_refractory = false en la neurona que acaba de disparar.

Red determinista de 2 neuronas: la 0 está estimulada con probabilidad 1 por
paso (dispara cada 2 pasos: el estímulo que llega en su paso de disparo se
descarta); la 1 recibe a la 0 con retardo de 18 pasos y tiene refractario de
22 pasos, así que durante el refractario le llegan ~11 spikes que deben
descartarse. Se compara el número de spikes con la referencia escalar, y se
comprueba que la prueba detecta el fallo (sin la guarda, la cuenta cambia).

No usa la GPU: corre en el dispositivo "cpu" de PyTorch (venv de GPU).

    /root/teseo-fly/.venv-gpu/bin/python tests/test_motor_gpu.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "gpu"))

import numpy as np

try:
    import torch
except ImportError:  # el venv de CPU no tiene torch
    torch = None

N_PASOS = 400
PESO = 20.0          # 'Excitatory x Connectivity' de la sinapsis 0 → 1 (5,5 mV por spike)


def referencia(m, n_pasos=N_PASOS, peso=PESO, guarda=True, modo1=0, abc1=(0.0, 0.0, 0.0)):
    """Copia escalar del orden y las guardas del C++ que genera Brian2 (ver motor_gpu.py)."""
    v = np.array([m.V_0, m.V_0])
    g = np.zeros(2)
    ultimo = np.array([-10**6, -10**6])
    rfc = np.array([0, 0 if modo1 else m.PASOS_RFC])          # 0 estimulada; reemplazos sin refractario
    modo = np.array([0, modo1])
    cola = {}
    cuenta = np.zeros(2, int)
    for n in range(n_pasos):
        libre = (n - ultimo) >= rfc                             # stateupdater
        v_n = m.V_0 + (v - m.V_0) * m.E_V + g * m.C_G
        g_n = g * m.E_G
        v, g = np.where(libre, v_n, v), np.where(libre, g_n, g)
        spk = libre & (modo == 0) & (v > m.V_TH)                # thresholder
        if modo1 == 4:                                          # tasa filtrada con probabilidad 1 si λ·dt ≥ 1
            a, b, c = abc1
            lam = min(max(a * (v[1] - m.V_0) + b, 0.0), c)
            spk[1] = lam * m.DT * 1e-3 >= 1.0
        nr = libre & ~spk                                       # not_refractory = false al disparar
        ultimo = np.where(spk, n, ultimo)
        for j in np.flatnonzero(spk):                           # push (retardo 18)
            if j == 0:
                cola[n + m.PASOS_DLY] = cola.get(n + m.PASOS_DLY, 0.0) + peso * m.W_SYN
        llega = cola.pop(n, 0.0)                                # pre recurrente
        if nr[1] or not guarda:
            g[1] += llega
        if nr[0] or not guarda:                                 # estímulo con prob. 1, retardo 0
            v[0] += m.W_POI
        v = np.where(spk & (modo < 4) & (modo != 3), m.V_RST, v)   # reset
        g = np.where(spk & (modo == 0), 0.0, g)
        cuenta += spk
    return cuenta


def gpu(m, modo1=0, abc1=(0.0, 0.0, 0.0)):
    mot = m.MotorGPU(np.array([0]), np.array([1]), np.array([PESO], np.float32), 2, dispositivo="cpu",
                     compilar=False)
    a, b, c = (np.array([[0.0, x]], np.float32) for x in abc1)
    e = m.Ensayos(cand=np.array([0]), tasas=np.array([[1e4]], np.float32), estimulada=np.array([[True]]),
                  modo=np.array([[0, modo1]], np.int8), a=a, b=b, c=c)
    return mot.correr(e, N_PASOS, semilla=1).cpu().numpy()[0]


def test_refractario_descarta_entradas():
    import motor_gpu as m
    ref = referencia(m)
    sin_guarda = referencia(m, guarda=False)
    assert ref[0] == N_PASOS // 2, ref                     # la estimulada dispara cada 2 pasos
    assert ref[1] > 0
    assert not np.array_equal(ref, sin_guarda), "la prueba no distingue el caso refractario"
    assert np.array_equal(gpu(m), ref), (gpu(m), ref, sin_guarda)


def test_reemplazo_que_dispara_no_recibe_en_ese_paso():
    # Unidad tasa_filtrada (modo 4) con λ·dt ≥ 1 en cuanto v supera v_0: su disparo
    # depende de cuánto g acumuló, y g solo acumula en los pasos en que no dispara.
    # Ojo: este caso solo comprueba equivalencia; no distingue el fallo de la primera
    # versión (da lo mismo con y sin la guarda). El que lo detecta es el de arriba
    # (6 spikes con la guarda, 9 sin ella, 9 con el motor viejo).
    import motor_gpu as m
    abc = (1e9, 0.0, 1e5)          # λ·dt ≥ 1 en cuanto v > v_0 + 1e-5 mV: determinista
    ref = referencia(m, modo1=4, abc1=abc)
    assert np.array_equal(gpu(m, modo1=4, abc1=abc), ref), (gpu(m, modo1=4, abc1=abc), ref)


if __name__ == "__main__":
    if torch is None:
        print("sin torch: se omite (correr con el venv de GPU)")
        sys.exit(0)
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("ok", nombre)
