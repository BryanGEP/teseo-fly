"""Motor compilado (Brian2 cpp_standalone) para correr muchos ensayos sin recompilar.

El modelo de Shiu se compila UNA vez a un binario de C++. Cada ensayo es una
ejecución de ese binario, en la que cambian por línea de comandos:

  * la tasa Poisson de cada neurona estimulable (`estimulo.rates`),
  * el periodo refractario por neurona (Shiu lo pone en 0 en las estimuladas),
  * el *modo* de cada neurona y sus parámetros (reemplazo / silenciamiento),

y la semilla aleatoria, que se lee de la variable de entorno TESEO_SEMILLA
mediante código inyectado en el `main.cpp` generado.

Modelo de neurona
-----------------
Es el LIF de Shiu et al. (`model.create_model`, mismas ecuaciones, constantes,
reset y sinapsis) con tres agregados que no alteran la dinámica original:

  * `ent`: la entrada sináptica filtrada (tau_ent = t_mbr). Recibe exactamente
    los mismos pesos que `g` (on_pre: g += w; ent += w), pero NO se reinicia
    con los spikes ni se congela en el periodo refractario. Es la "entrada" que
    ven las neuronas de reemplazo.
  * `ent_sum`: suma de todos los pesos sinápticos recibidos en el ensayo. La
    entrada media es tau_ent·ent_sum/T, salvo el último ~tau_ent del ensayo, que
    queda sin integrar (~2 % con T = 1 s). Se acumula en la sinapsis porque el
    integrador 'linear' no admite una ecuación dx/dt = ent.
  * `modo` y parámetros por neurona, que eligen la regla de disparo:

        modo 0  LIF original:  v > v_th
        modo 1  "tasa":        Poisson con tasa max(0, g_r·ent + b_r)
        modo 2  "binaria":     Poisson a r_fija si ent > theta, si no 0
        modo 3  "congelada":   Poisson a r_fija, sin importar la entrada
        modo 4  "silenciada":  nunca dispara

Con todas las neuronas en modo 0 el modelo es el original: el `rand()` del
umbral solo se evalúa en neuronas con modo ≠ 0, porque C++ corta en
cortocircuito el `and`. Verificado en notes/fase2.md.

Diferencia con el original en el estímulo: Shiu usa un `PoissonInput` por
neurona estimulada, con la tasa fija al compilar. Aquí se usa un `PoissonGroup`
conectado 1:1 (ver notes/fase1_velocidad.md): la equivalencia es estadística.

Requiere un compilador de C++ (gcc/clang). En este proyecto se usa desde WSL.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DIR_BUILD = Path(os.environ.get("TESEO_BUILD", Path.home() / ".cache" / "teseo" / "build"))
VERSION_MODELO = "reemplazable-v2"  # cambia el hash del build si cambia el modelo

_CODIGO_SEMILLA = """
{
    const char* _teseo_semilla = std::getenv("TESEO_SEMILLA");
    if (_teseo_semilla != NULL) {
        unsigned long _s = std::strtoul(_teseo_semilla, NULL, 10);
        for (int _i = 0; _i < %d; _i++)
            brian::_random_generators[_i].seed(_s + _i);
    }
}
"""

_EQS_EXTRA = """
dent/dt = -ent / tau_ent       : volt
ent_sum                        : volt
modo                           : integer (constant)
g_r                            : hertz / volt (constant)
b_r                            : hertz (constant)
r_fija                         : hertz (constant)
theta                          : volt (constant)
"""

_UMBRAL = (
    "(modo == 0 and v > v_th)"
    " or (modo == 1 and rand() < clip(g_r * ent + b_r, 0*Hz, 1e5*Hz) * dt)"
    " or (modo == 2 and ent > theta and rand() < r_fija * dt)"
    " or (modo == 3 and rand() < r_fija * dt)"
)

MODOS = {"original": 0, "tasa": 1, "binaria": 2, "congelada": 3, "silenciada": 4}

# Parámetros que quedan "horneados" en el binario.
_PARAMS_COMPILADOS = ("t_run", "v_0", "v_rst", "v_th", "t_mbr", "tau", "t_rfc", "t_dly", "w_syn", "f_poi", "eqs", "eq_th", "eq_rst")


def hay_compilador() -> bool:
    return os.name != "nt" and shutil.which("g++") is not None


def _huella_build(candidatos, params, ruta_comp, ruta_con) -> str:
    h = hashlib.sha256()
    h.update(VERSION_MODELO.encode())
    h.update(json.dumps([int(c) for c in candidatos]).encode())
    for k in _PARAMS_COMPILADOS:
        h.update(f"{k}={params[k]!r}".encode())
    h.update(f"{Path(ruta_comp).name}|{Path(ruta_con).name}".encode())
    return h.hexdigest()[:16]


@dataclass
class ConfigNeuronas:
    """Modo y parámetros de cada neurona (arreglos de largo N, en orden de Brian).

    Unidades SI: g_r en Hz/V, b_r y r_fija en Hz, theta en V.
    """
    modo: np.ndarray
    g_r: np.ndarray
    b_r: np.ndarray
    r_fija: np.ndarray
    theta: np.ndarray

    @classmethod
    def original(cls, n):
        z = np.zeros(n)
        return cls(np.zeros(n, dtype=np.int32), z.copy(), z.copy(), z.copy(), z.copy())

    def copia(self):
        return ConfigNeuronas(*(x.copy() for x in (self.modo, self.g_r, self.b_r, self.r_fija, self.theta)))


class MoscaCompilada:
    """Modelo de Shiu (reemplazable) compilado, listo para ejecutar ensayos en paralelo.

    Parameters
    ----------
    candidatos : list
        IDs de FlyWire de todas las neuronas que algún ensayo podría estimular.
    params : dict
        Parámetros de Shiu (ver `teseo.simulacion.parametros_shiu`). `t_run` y las
        constantes del modelo quedan fijas; `r_poi`/`r_poi2` se ignoran aquí.
    """

    def __init__(self, candidatos, params, ruta_comp=None, ruta_con=None, dir_build: Path | None = None):
        from .simulacion import RUTA_COMP_630, RUTA_CON_630

        self.ruta_comp = Path(ruta_comp or RUTA_COMP_630)
        self.ruta_con = Path(ruta_con or RUTA_CON_630)
        self.candidatos = [int(c) for c in dict.fromkeys(candidatos)]
        self.params = params
        self.t_run_s = float(params["t_run"])

        df_comp = pd.read_csv(self.ruta_comp, index_col=0)
        self.fly2i = {int(f): i for i, f in enumerate(df_comp.index)}
        self.i2fly = np.array(df_comp.index, dtype=np.int64)
        self.n_neuronas = len(df_comp)

        huella = _huella_build(self.candidatos, params, self.ruta_comp, self.ruta_con)
        self.dir = Path(dir_build or DIR_BUILD) / huella
        t0 = time.perf_counter()
        self._construir()
        self.t_compilacion = time.perf_counter() - t0

    # ------------------------------------------------------------------ build
    def _crear_modelo(self, p):
        """Copia de `model.create_model` de Shiu + variables de reemplazo."""
        from brian2 import NeuronGroup, SpikeMonitor, Synapses, mV

        df_con = pd.read_parquet(self.ruta_con, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
        neu = NeuronGroup(
            N=self.n_neuronas,
            model=p["eqs"] + _EQS_EXTRA,
            method="linear",
            threshold=_UMBRAL,
            reset=p["eq_rst"],
            refractory="rfc",
            name="default_neurons",
            namespace={**p, "tau_ent": p["t_mbr"]},
        )
        neu.v = p["v_0"]
        neu.g = 0
        neu.rfc = p["t_rfc"]
        syn = Synapses(neu, neu, "w : volt", on_pre="g += w; ent += w; ent_sum += w", delay=p["t_dly"], name="default_synapses")
        syn.connect(i=df_con["Presynaptic_Index"].values, j=df_con["Postsynaptic_Index"].values)
        syn.w = df_con["Excitatory x Connectivity"].values * p["w_syn"]
        return neu, syn, SpikeMonitor(neu)

    def _construir(self):
        import warnings

        from brian2 import Hz, Network, PoissonGroup, Synapses, device, prefs, set_device

        warnings.filterwarnings("ignore", module="brian2")
        set_device("cpp_standalone", build_on_run=False)
        device.reinit()  # permite varios builds en el mismo proceso
        device.activate(build_on_run=False)
        prefs.devices.cpp_standalone.openmp_threads = 0  # 1 hilo por ensayo; el paralelismo es entre ensayos
        p = self.params

        neu, syn, mon = self._crear_modelo(p)
        idx = np.array([self.fly2i[c] for c in self.candidatos])
        est = PoissonGroup(len(idx), rates=np.zeros(len(idx)) * Hz, name="estimulo")
        s_est = Synapses(est, neu, on_pre="v += w_poi", namespace={"w_poi": p["w_syn"] * p["f_poi"]}, name="estimulo_syn")
        s_est.connect(i=np.arange(len(idx)), j=idx)

        net = Network(neu, syn, mon, est, s_est)
        device.apply_run_args()
        device.insert_code("main", _CODIGO_SEMILLA % 1)
        net.run(p["t_run"])
        device.build(directory=str(self.dir), compile=True, run=False, with_output=False)

        self._dev = device
        self._vistas = {"rates": est.rates, "rfc": neu.rfc, "modo": neu.modo, "g_r": neu.g_r, "b_r": neu.b_r,
                        "r_fija": neu.r_fija, "theta": neu.theta}
        self._arch_i = device.get_array_filename(mon.variables["i"])
        self._arch_t = device.get_array_filename(mon.variables["t"])
        self._arch_ent = device.get_array_filename(neu.variables["ent_sum"])
        self._tau_ent = float(p["t_mbr"])

    # ------------------------------------------------------------------ args
    def _arg(self, nombre, valor) -> str:
        from brian2 import Hz, second, volt

        unidad = {"rates": Hz, "rfc": second, "modo": 1, "g_r": Hz / volt, "b_r": Hz, "r_fija": Hz, "theta": volt}[nombre]
        nombre_var, cadena, archivo, arr = self._dev._prepare_variableview_run_arg(self._vistas[nombre], valor * unidad)
        if archivo:
            ruta = self.dir / "static_arrays" / archivo
            ruta.parent.mkdir(parents=True, exist_ok=True)
            if not ruta.exists():
                tmp = ruta.with_suffix(f".{os.getpid()}.{id(arr)}.tmp")
                arr.tofile(tmp)
                tmp.replace(ruta)
        return f"{nombre_var}={cadena}"

    def preparar(self, tasas_hz: dict, silenciar=(), config: ConfigNeuronas | None = None) -> list[str]:
        """Argumentos de línea de comandos para un ensayo.

        tasas_hz: {flywire_id: Hz} para las neuronas candidatas (las demás a 0).
        silenciar: IDs que nunca disparan (modo 4; equivale a `model.silence`).
        config: modo y parámetros por neurona (reemplazos); None = todas originales.
        """
        rates = np.zeros(len(self.candidatos))
        rfc = np.full(self.n_neuronas, float(self.params["t_rfc"]))
        pos = {c: k for k, c in enumerate(self.candidatos)}
        for f, r in tasas_hz.items():
            if f not in pos:
                raise KeyError(f"La neurona {f} no es candidata a estímulo en este build")
            rates[pos[f]] = float(r)
            rfc[self.fly2i[f]] = 0.0  # igual que model.poi
        args = [self._arg("rates", rates)]

        if silenciar:
            config = (config or ConfigNeuronas.original(self.n_neuronas)).copia()
            config.modo[[self.fly2i[int(f)] for f in silenciar]] = MODOS["silenciada"]
        if config is not None and np.any(config.modo != 0):
            # Las unidades Poisson no tienen refractario (su tasa ya es la objetivo).
            rfc[(config.modo >= 1) & (config.modo <= 3)] = 0.0
            args += [self._arg("modo", config.modo.astype(np.int32)), self._arg("g_r", config.g_r),
                     self._arg("b_r", config.b_r), self._arg("r_fija", config.r_fija), self._arg("theta", config.theta)]
        args.append(self._arg("rfc", rfc))
        return args

    # ------------------------------------------------------------------ run
    def correr(self, args: list[str], semilla: int, etiqueta: str, registrar: bool = False):
        """Ejecuta un ensayo.

        Devuelve {índice_brian: tiempos de spike [s]}; con `registrar=True`,
        también la entrada sináptica media de cada neurona [V] (float32, largo N).
        """
        dir_res = self.dir / "res" / etiqueta
        dir_res.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TESEO_SEMILLA=str(int(semilla) % (2**32)))
        r = subprocess.run(["./main", "--results_dir", str(dir_res) + "/", *args], cwd=self.dir, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"El binario falló ({r.returncode}): {r.stderr[-2000:]}")
        i = np.fromfile(dir_res / self._arch_i, dtype=np.int32)
        t = np.fromfile(dir_res / self._arch_t, dtype=np.float64)
        ent = None
        if registrar:
            ent = (np.fromfile(dir_res / self._arch_ent, dtype=np.float64) * self._tau_ent / self.t_run_s).astype(np.float32)
        shutil.rmtree(dir_res, ignore_errors=True)
        orden = np.argsort(i, kind="stable")
        i, t = i[orden], t[orden]
        unicos, inicio = np.unique(i, return_index=True)
        trenes = {int(u): tt for u, tt in zip(unicos, np.split(t, inicio[1:]))}
        return (trenes, ent) if registrar else trenes

    def correr_lote(self, trabajos: list[tuple], n_proc: int, registrar: bool = False) -> list:
        """Corre muchos ensayos en paralelo (un proceso del binario por ensayo)."""
        with ThreadPoolExecutor(max_workers=n_proc) as ex:
            return list(ex.map(lambda tr: self.correr(*tr, registrar=registrar), trabajos))
