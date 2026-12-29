"""Motor de prueba en GPU (PyTorch + CUDA) del LIF de Shiu et al. (2024).

NO es el motor oficial (ese es `src/teseo/motor.py`, Brian2 cpp_standalone en
CPU). Es una reimplementación aparte para medir si la GPU da los mismos
resultados estadísticos y cuánto más rápido.

Replica paso a paso el esquema de Brian2 del motor oficial (dt = 0,1 ms):

  orden por paso (planificador de Brian: groups → thresholds → synapses → resets)
    1. groups      not_refractory = (n − último_spike) ≥ pasos(rfc);
                   integración exacta ("linear") de
                       dv/dt = (v_0 − v + g)/t_mbr,  dg/dt = −g/tau
                   solo en las neuronas no refractarias ("unless refractory")
    2. thresholds  original: v > v_th y no refractaria; reemplazos (tasa,
                   tasa_filtrada, binaria, congelada, tasa_regular) con su
                   regla Poisson; silenciada nunca. El estímulo es un
                   PoissonGroup: rand() < tasa·dt
    3. synapses    estímulo (retardo 0): v += w_syn·f_poi en su neurona;
                   recurrentes (retardo 1,8 ms = 18 pasos): g += w de los
                   spikes de hace 18 pasos. Ambos solo en neuronas no
                   refractarias: Brian genera `if(not_refractory) g += w`
                   porque g y v son "unless refractory", y el umbral pone
                   not_refractory = false en la neurona que acaba de disparar.
                   (La primera versión de este motor no lo hacía y daba ~20 %
                   más actividad que la CPU con estímulos fuertes.)
    4. resets      v = v_rst (salvo tasa_filtrada/regular), g = 0 solo en las
                   originales; último_spike = n

Lo que NO es igual: los números aleatorios (otro generador), y la precisión
(float32 en mV, frente a float64 en V en Brian). Por eso la equivalencia es
estadística, no bit a bit.

Un "lote" son B ensayos simulados a la vez. Cada ensayo tiene su propia
condición de estímulo y su propia configuración de neuronas (así un lote puede
mezclar condiciones y moscas). Estado de tamaño (N, B).

Spikes recurrentes: dirigidos por eventos. En cada paso se toman los pares
(neurona, ensayo) que dispararon, se expanden sus sinapsis de salida (CSR por
presináptica) y se suman en un búfer circular de 18 pasos con index_add_.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

# Parámetros de Shiu (external/Drosophila_brain_model/model.py, default_params), en ms y mV.
DT = 0.1          # ms
V_0 = -52.0       # mV
V_RST = -52.0
V_TH = -45.0
T_MBR = 20.0      # ms
TAU = 5.0         # ms
T_RFC = 2.2       # ms
T_DLY = 1.8       # ms
W_SYN = 0.275     # mV por sinapsis
F_POI = 250.0
W_POI = W_SYN * F_POI
ALFA_REGULAR = 0.56


def pasos(t_ms: float) -> int:
    """Como `brian2.core.clocks.timestep`: int((t + 1e-3·dt)/dt)."""
    return int((t_ms + 1e-3 * DT) / DT)


PASOS_RFC = pasos(T_RFC)   # 22
PASOS_DLY = pasos(T_DLY)   # 18

# Integración exacta del sistema lineal en un paso dt.
E_G = math.exp(-DT / TAU)
E_V = math.exp(-DT / T_MBR)
C_G = TAU / (TAU - T_MBR) * (E_G - E_V)   # aporte de g(t) a v(t + dt)


@dataclass
class Ensayos:
    """B ensayos a simular juntos. Todos los arreglos en orden de índice de Brian.

    cand: (K,) índices de las neuronas estimulables.
    tasas: (B, K) Hz del estímulo de cada ensayo.
    estimulada: (B, K) bool, neuronas de la condición (refractario 0, como `model.poi`).
    modo, a, b, c: (B, N) configuración interna de `motor._compactar`
        (0 original · 1 tasa/congelada · 2 binaria · 3 silenciada · 4 tasa_filtrada · 5 tasa_regular).
    """
    cand: np.ndarray
    tasas: np.ndarray
    estimulada: np.ndarray
    modo: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray


class MotorGPU:
    def __init__(self, pre: np.ndarray, post: np.ndarray, peso: np.ndarray, n: int, dispositivo="cuda",
                 compilar: bool = True):
        """pre, post: índices de Brian de cada sinapsis; peso: 'Excitatory x Connectivity'."""
        self.n = int(n)
        self.dev = torch.device(dispositivo)
        orden = np.argsort(pre, kind="stable")
        pre, post, peso = pre[orden], post[orden], peso[orden]
        cuenta = np.bincount(pre, minlength=self.n)
        self.rowptr = torch.from_numpy(np.concatenate([[0], np.cumsum(cuenta)]).astype(np.int64)).to(self.dev)
        self.grado = torch.from_numpy(cuenta.astype(np.int64)).to(self.dev)
        self.col = torch.from_numpy(post.astype(np.int64)).to(self.dev)
        self.w = torch.from_numpy((peso * W_SYN).astype(np.float32)).to(self.dev)   # mV
        self._paso_neuronas = torch.compile(_paso_neuronas, dynamic=False) if compilar else _paso_neuronas

    @torch.no_grad()
    def correr(self, e: Ensayos, n_pasos: int, semilla: int, registrar_todas: bool = False):
        """Simula los B ensayos. Devuelve conteos de spikes (B, N) int32 en la GPU."""
        dev, N = self.dev, self.n
        B = e.tasas.shape[0]
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(semilla) % (2**63))
        T = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)

        # Estado (N, B): neurona por fila, ensayo por columna.
        v = torch.full((N, B), V_0, dtype=torch.float32, device=dev)
        g = torch.zeros((N, B), dtype=torch.float32, device=dev)
        ultimo = torch.full((N, B), -10**6, dtype=torch.int32, device=dev)
        cuenta = torch.zeros((N, B), dtype=torch.int32, device=dev)
        buf = torch.zeros((PASOS_DLY, N, B), dtype=torch.float32, device=dev)

        modo = T(e.modo.T, torch.int8)
        rfc = torch.full((N, B), PASOS_RFC, dtype=torch.int32, device=dev)
        rfc[modo != 0] = 0                                # las unidades de reemplazo no tienen refractario
        cand = T(e.cand, torch.int64)
        est = T(e.estimulada.T, torch.bool)               # (K, B)
        rfc_c = rfc[cand]
        rfc_c[est] = 0
        rfc[cand] = rfc_c
        p_est = T(e.tasas.T * DT * 1e-3, torch.float32)   # prob. de spike del estímulo por paso (K, B)
        es_orig = modo == 0

        # Filas con reglas aleatorias (modos 1, 2, 4, 5 en algún ensayo).
        filas = torch.nonzero(((modo == 1) | (modo == 2) | (modo == 4) | (modo == 5)).any(1)).flatten()
        hay_r = len(filas) > 0
        if hay_r:
            m_r = modo[filas]
            a_r, b_r, c_r = (T(x.T, torch.float32)[filas] for x in (e.a, e.b, e.c))
            hay_regular = bool((m_r == 5).any())

        n_t = torch.zeros((), dtype=torch.int32, device=dev)   # paso actual como tensor (sin recompilar)
        for n in range(n_pasos):
            slot = n % PASOS_DLY
            n_t.fill_(n)
            # 1-2. integración + umbral de las originales (núcleo fusionado)
            spk, libre = self._paso_neuronas(v, g, ultimo, rfc, es_orig, n_t)
            # 2. reglas de reemplazo (rfc = 0 en esas unidades: siempre "no refractarias")
            if hay_r:
                vr, gr = v[filas], g[filas]
                lam_g = torch.clamp(a_r * gr + b_r, min=0.0) .minimum(c_r)
                lam_v = torch.clamp(a_r * (vr - V_0) + b_r, min=0.0).minimum(c_r)
                r = torch.rand(vr.shape, generator=gen, device=dev)
                s = (m_r == 1) & (r < lam_g * (DT * 1e-3))
                s |= (m_r == 2) & (gr > a_r) & (r < b_r * (DT * 1e-3))
                s |= (m_r == 4) & (r < lam_v * (DT * 1e-3))
                if hay_regular:
                    edad = (n - ultimo[filas]).float() * (DT * 1e-3)
                    s |= (m_r == 5) & (edad * lam_v > ALFA_REGULAR) & (r < lam_v * (DT * 1e-3) / (1 - ALFA_REGULAR))
                spk[filas] |= s
            # 3. sinapsis: estímulo (retardo 0) y recurrentes que llegan ahora. Como en
            #    Brian ("unless refractory"), solo actúan sobre neuronas no refractarias;
            #    el umbral marca refractaria a la que acaba de disparar (aun con rfc = 0).
            acepta = libre & ~spk
            disp_est = torch.rand(p_est.shape, generator=gen, device=dev) < p_est
            v.index_add_(0, cand, (disp_est & acepta[cand]).float() * W_POI)
            g += buf[slot] * acepta
            buf[slot].zero_()
            idx = torch.nonzero(spk)                      # (S, 2): neurona, ensayo
            if len(idx):
                i, bb = idx[:, 0], idx[:, 1]
                gr_ = self.grado[i]
                total = int(gr_.sum())
                if total:
                    inicio = torch.repeat_interleave(self.rowptr[i], gr_, output_size=total)
                    ofs = torch.arange(total, device=dev) - torch.repeat_interleave(
                        torch.cumsum(gr_, 0) - gr_, gr_, output_size=total)
                    ar = inicio + ofs
                    dest = self.col[ar] * B + torch.repeat_interleave(bb, gr_, output_size=total)
                    buf[slot].view(-1).index_add_(0, dest, self.w[ar])   # llega en n + 18 (mismo slot)
            # 4. reset
            _reset(v, g, ultimo, cuenta, spk, modo, n_t)
        return cuenta.T.contiguous()


def _paso_neuronas(v, g, ultimo, rfc, es_orig, n):
    libre = (n - ultimo) >= rfc
    v_n = V_0 + (v - V_0) * E_V + g * C_G
    g_n = g * E_G
    v.copy_(torch.where(libre, v_n, v))
    g.copy_(torch.where(libre, g_n, g))
    return libre & es_orig & (v > V_TH), libre


def _reset(v, g, ultimo, cuenta, spk, modo, n):
    v_rst = spk & (modo < 4) & (modo != 3)
    v.masked_fill_(v_rst, V_RST)
    g.masked_fill_(spk & (modo == 0), 0.0)
    ultimo.copy_(torch.where(spk, n, ultimo))
    cuenta += spk.int()
