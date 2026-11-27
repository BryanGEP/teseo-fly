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
Es el LIF de Shiu et al. (`model.create_model`: mismas ecuaciones, constantes,
sinapsis y reset) con dos agregados que no alteran la dinámica original:

  * `modo_i` y tres parámetros por neurona (`a_r`, `b_r`, `c_r`), que eligen la
    regla de disparo. Los códigos externos (`MODOS`, `ConfigNeuronas`) se traducen así:

        original       v > v_th                                        (LIF de Shiu)
        tasa           Poisson a clip(a·g/mV + b, 0, c) Hz
        tasa_filtrada  Poisson a clip(a·(v − v_0)/mV + b, 0, c) Hz
        congelada      Poisson a b Hz             (= tasa con a = 0)
        binaria        Poisson a b Hz si g > a mV, si no 0
        silenciada     nunca dispara

        tasa_regular   como tasa_filtrada, pero con disparo más regular que Poisson
                       (ver abajo)

    `c` es el tope de tasa de la neurona (1e5 Hz = sin tope).

    "tasa_regular" es un proceso de renovación con tiempo muerto relativo: con
    λ = clip(a·(v − v_0)/mV + b, 0, c), la neurona no puede disparar mientras
    edad·λ ≤ α (edad = t − lastspike) y después dispara como Poisson a λ/(1 − α).
    Con λ constante, el ISI es α/λ + Exp(media (1 − α)/λ): media 1/λ y CV = 1 − α.
    No necesita variables nuevas, porque `lastspike` ya existe por el periodo
    refractario. α (`ALFA_REGULAR`) es global y queda fijo al compilar.

    La "entrada sináptica" de una neurona de reemplazo es su propia `g`, la
    corriente sináptica del LIF (filtrada con tau = 5 ms). En el original `g`
    vuelve a 0 con cada spike. El reset es ahora `g = g·[modo ≠ original]`:
    idéntico para las neuronas originales, y en las de reemplazo `g` sigue
    integrando su entrada sin reiniciarse.

    En "tasa_filtrada" la entrada es `v − v_0`. Por la ecuación de Shiu,
    dv/dt = (v_0 − v + g)/t_mbr, eso es `g` filtrada otra vez con t_mbr = 20 ms
    y ganancia 1: misma media que `g` (los parámetros ajustados sirven tal cual)
    pero con fluctuaciones más chicas. Para eso el reset no toca `v` en este modo.
  * Solo en el binario de *registro*: `ent_sum`, la suma de los pesos recibidos
    en el ensayo. La entrada media es tau·ent_sum/T (salvo el último ~tau del
    ensayo, que queda sin integrar).

Rendimiento: el umbral y el reset se evalúan en las 127 400 neuronas en cada
paso, y Brian carga todas las variables que mencionan aunque el `and` las
descarte. Con una variable de entrada aparte (`ent`, `ent += w` en cada
sinapsis) y 6 parámetros float64, un ensayo de 1 s con 12 procesos pasaba de
~3,6 s a ~17,7 s por saturación de memoria. Por eso: dos parámetros float32,
`modo_i` en int8, la entrada es `g` y `ent_sum` vive solo en el binario de registro.

Con todas las neuronas en modo original los spikes son idénticos bit a bit a los
del modelo sin reemplazos: el `rand()` solo se evalúa si modo ≠ original, por el
cortocircuito de C++.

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
VERSION_MODELO = "reemplazable-v7"  # cambia el hash del build si cambia el modelo
# α de "tasa_regular": CV objetivo = 1 − α (ver notes/fase2.md, Fase 2c).
# 0,56 = 1 − 0,44, la mediana del CV de los ISI de las neuronas activas en la original.
ALFA_REGULAR = float(os.environ.get("TESEO_ALFA_REGULAR", "0.56"))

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

# Representación interna (ver docstring del módulo).
#   modo_i 0 original · 1 tasa/congelada · 2 binaria · 3 silenciada · 4 tasa filtrada
_EQS_EXTRA = """
modo_i                         : integer (constant)
a_r                            : 1 (constant)
b_r                            : 1 (constant)
c_r                            : 1 (constant)
"""
_EQS_REGISTRO = """
ent_sum                        : volt
"""
_DTYPES = {"a_r": np.float32, "b_r": np.float32, "c_r": np.float32, "modo_i": np.int8}
SIN_TOPE = 1e5  # Hz

_UMBRAL = (
    "(modo_i == 0 and v > v_th)"
    " or (modo_i == 1 and rand() < clip(a_r * g / mV + b_r, 0, c_r) * Hz * dt)"
    " or (modo_i == 2 and g > a_r * mV and rand() < b_r * Hz * dt)"
    " or (modo_i == 4 and rand() < clip(a_r * (v - v_0) / mV + b_r, 0, c_r) * Hz * dt)"
)
# Solo en el binario "regular": mencionar `lastspike` y `t` hace que Brian los lea
# para las 127 400 neuronas en cada paso (~25 % más lento), así que va aparte.
_UMBRAL_REGULAR = (
    " or (modo_i == 5 and (t - lastspike) * clip(a_r * (v - v_0) / mV + b_r, 0, c_r) * Hz > alfa_reg"
    "     and rand() < clip(a_r * (v - v_0) / mV + b_r, 0, c_r) * Hz * dt / (1 - alfa_reg))"
)
# Reset de Shiu ('v = v_rst; w = 0; g = 0 * mV'; `w` es una variable temporal sin
# efecto), salvo que las neuronas de reemplazo no reinician `g`, y las de tasa
# filtrada/regular tampoco `v` (v_rst + 0 = v_rst exacto en las originales).
_RESET = "v = v_rst + (v - v_rst) * int(modo_i >= 4); g = g * int(modo_i != 0)"

# Códigos externos (los que usa ConfigNeuronas / reemplazo.py).
MODOS = {"original": 0, "tasa": 1, "binaria": 2, "congelada": 3, "silenciada": 4, "tasa_filtrada": 5,
         "tasa_regular": 6}

# Parámetros que quedan "horneados" en el binario.
_PARAMS_COMPILADOS = ("t_run", "v_0", "v_rst", "v_th", "t_mbr", "tau", "t_rfc", "t_dly", "w_syn", "f_poi", "eqs", "eq_th", "eq_rst")


def hay_compilador() -> bool:
    return os.name != "nt" and shutil.which("g++") is not None


def _huella_build(candidatos, params, ruta_comp, ruta_con, registro=False, regular=False) -> str:
    h = hashlib.sha256()
    h.update(f"{VERSION_MODELO}|registro={registro}".encode())
    if regular:
        h.update(f"|regular|alfa={ALFA_REGULAR!r}".encode())
    h.update(json.dumps([int(c) for c in candidatos]).encode())
    for k in _PARAMS_COMPILADOS:
        h.update(f"{k}={params[k]!r}".encode())
    h.update(f"{Path(ruta_comp).name}|{Path(ruta_con).name}".encode())
    return h.hexdigest()[:16]


@dataclass
class ConfigNeuronas:
    """Modo y parámetros de cada neurona (arreglos de largo N, en orden de Brian).

    Unidades SI: g_r en Hz/V, b_r, r_fija y tope en Hz, theta en V.
    `tope` solo aplica a "tasa" y "tasa_filtrada" (inf = sin tope).
    """
    modo: np.ndarray
    g_r: np.ndarray
    b_r: np.ndarray
    r_fija: np.ndarray
    theta: np.ndarray
    tope: np.ndarray

    @classmethod
    def original(cls, n):
        z = np.zeros(n)
        return cls(np.zeros(n, dtype=np.int32), z.copy(), z.copy(), z.copy(), z.copy(), np.full(n, np.inf))

    def copia(self):
        return ConfigNeuronas(*(x.copy() for x in (self.modo, self.g_r, self.b_r, self.r_fija, self.theta, self.tope)))


def _compactar(c: ConfigNeuronas):
    """Traduce ConfigNeuronas (códigos externos, SI) a (modo_i, a, b, c) internos."""
    m = c.modo
    modo_i = np.zeros(len(m), dtype=np.int8)
    a = np.zeros(len(m), dtype=np.float32)
    b = np.zeros(len(m), dtype=np.float32)
    tope = np.zeros(len(m), dtype=np.float32)
    for externo, interno in (("tasa", 1), ("tasa_filtrada", 4), ("tasa_regular", 5)):
        t = m == MODOS[externo]
        modo_i[t], a[t], b[t] = interno, c.g_r[t] * 1e-3, c.b_r[t]          # Hz/V -> Hz/mV
        tope[t] = np.minimum(c.tope[t], SIN_TOPE)
    k = m == MODOS["congelada"]
    modo_i[k], a[k], b[k], tope[k] = 1, 0.0, c.r_fija[k], SIN_TOPE
    bi = m == MODOS["binaria"]
    modo_i[bi], a[bi], b[bi] = 2, c.theta[bi] * 1e3, c.r_fija[bi]  # V -> mV
    modo_i[m == MODOS["silenciada"]] = 3
    # Unidades cuya tasa es 0 para cualquier entrada (las que nunca dispararon en la
    # batería) son exactamente equivalentes a silenciadas, pero sin gastar un
    # número aleatorio por paso: se pasan a modo 3.
    nula = (np.isin(modo_i, (1, 4, 5)) & (((a == 0) & (b <= 0)) | (tope <= 0))) | ((modo_i == 2) & (b <= 0))
    modo_i[nula] = 3
    return modo_i, a, b, tope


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

    def __init__(self, candidatos, params, ruta_comp=None, ruta_con=None, dir_build: Path | None = None,
                 registro: bool = False, regular: bool = False):
        from .simulacion import RUTA_COMP_630, RUTA_CON_630

        self.ruta_comp = Path(ruta_comp or RUTA_COMP_630)
        self.ruta_con = Path(ruta_con or RUTA_CON_630)
        self.candidatos = [int(c) for c in dict.fromkeys(candidatos)]
        self.params = params
        self.t_run_s = float(params["t_run"])
        self.registro = registro
        self.regular = regular

        df_comp = pd.read_csv(self.ruta_comp, index_col=0)
        self.fly2i = {int(f): i for i, f in enumerate(df_comp.index)}
        self.i2fly = np.array(df_comp.index, dtype=np.int64)
        self.n_neuronas = len(df_comp)

        huella = _huella_build(self.candidatos, params, self.ruta_comp, self.ruta_con, registro, regular)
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
            model=p["eqs"] + _EQS_EXTRA + (_EQS_REGISTRO if self.registro else ""),
            method="linear",
            threshold=_UMBRAL + (_UMBRAL_REGULAR if self.regular else ""),
            reset=_RESET,
            refractory="rfc",
            name="default_neurons",
            namespace={**p, "alfa_reg": ALFA_REGULAR},
            dtype=_DTYPES,
        )
        neu.v = p["v_0"]
        neu.g = 0
        neu.rfc = p["t_rfc"]
        syn = Synapses(neu, neu, "w : volt", on_pre="g += w" + ("; ent_sum += w" if self.registro else ""), delay=p["t_dly"], name="default_synapses")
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
        # Referencias fuertes: las vistas de Brian solo guardan weakrefs a sus grupos, y
        # al construir otro binario en el mismo proceso los grupos se liberarían.
        self._objetos = (net, neu, syn, mon, est, s_est)
        self._vistas = {"rates": est.rates, "rfc": neu.rfc, "modo_i": neu.modo_i, "a_r": neu.a_r, "b_r": neu.b_r,
                        "c_r": neu.c_r}
        self._arch_i = device.get_array_filename(mon.variables["i"])
        self._arch_t = device.get_array_filename(mon.variables["t"])
        self._arch_ent = device.get_array_filename(neu.variables["ent_sum"]) if self.registro else None
        self._tau_ent = float(p["tau"])

    # ------------------------------------------------------------------ args
    def _arg(self, nombre, valor) -> str:
        from brian2 import Hz, second, volt

        unidad = {"rates": Hz, "rfc": second, "modo_i": 1, "a_r": 1, "b_r": 1, "c_r": 1}[nombre]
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
            rfc[np.isin(config.modo, [MODOS[k] for k in ("tasa", "binaria", "congelada", "tasa_filtrada",
                                                         "tasa_regular")])] = 0.0
            modo_i, a, b, c = _compactar(config)
            if np.any(modo_i == 5) and not self.regular:
                raise RuntimeError("tasa_regular requiere un binario compilado con regular=True")
            args += [self._arg("modo_i", modo_i), self._arg("a_r", a), self._arg("b_r", b), self._arg("c_r", c)]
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
            if not self.registro:
                raise RuntimeError("Este binario no registra la entrada; crea MoscaCompilada(..., registro=True)")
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
