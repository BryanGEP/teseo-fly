"""Motor compilado (Brian2 cpp_standalone) para correr muchos ensayos sin recompilar.

El modelo de Shiu se compila UNA vez a un binario de C++. Cada ensayo es una
ejecución de ese binario, en la que cambian por línea de comandos:

  * la tasa Poisson de cada neurona estimulable (`estimulo.rates`),
  * el periodo refractario por neurona (Shiu lo pone en 0 en las estimuladas),
  * los pesos sinápticos (para silenciar neuronas),

y la semilla aleatoria, que se lee de la variable de entorno TESEO_SEMILLA
mediante código inyectado en el `main.cpp` generado.

Diferencia con el original: Shiu usa un `PoissonInput` por neurona estimulada,
cuya tasa queda fija al compilar. Aquí se usa un `PoissonGroup` conectado 1:1
con peso `w_syn * f_poi` y sin retardo. El proceso estocástico es el mismo
(un evento de Bernoulli con p = tasa·dt por paso, sumado a v en el slot
'synapses'), pero el orden en que se consumen los números aleatorios cambia, así
que la equivalencia con el backend numpy es estadística, no bit a bit (ver
notes/fase1_velocidad.md).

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
from pathlib import Path

import numpy as np
import pandas as pd


DIR_BUILD = Path(os.environ.get("TESEO_BUILD", Path.home() / ".cache" / "teseo" / "build"))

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

# Parámetros que quedan "horneados" en el binario.
_PARAMS_COMPILADOS = ("t_run", "v_0", "v_rst", "v_th", "t_mbr", "tau", "t_rfc", "t_dly", "w_syn", "f_poi", "eqs", "eq_th", "eq_rst")


def hay_compilador() -> bool:
    return os.name != "nt" and shutil.which("g++") is not None


def _huella_build(candidatos, params, ruta_comp, ruta_con) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([int(c) for c in candidatos]).encode())
    for k in _PARAMS_COMPILADOS:
        h.update(f"{k}={params[k]!r}".encode())
    h.update(f"{Path(ruta_comp).name}|{Path(ruta_con).name}".encode())
    return h.hexdigest()[:16]


class MoscaCompilada:
    """Modelo de Shiu compilado, listo para ejecutar ensayos en paralelo.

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
    def _construir(self):
        import warnings

        from brian2 import Hz, Network, PoissonGroup, Synapses, device, prefs, set_device

        import model as shiu

        warnings.filterwarnings("ignore", module="brian2")
        set_device("cpp_standalone", build_on_run=False)
        device.reinit()  # permite varios builds en el mismo proceso
        device.activate(build_on_run=False)
        prefs.devices.cpp_standalone.openmp_threads = 0  # 1 hilo por ensayo; el paralelismo es entre ensayos
        p = self.params

        neu, syn, mon = shiu.create_model(str(self.ruta_comp), str(self.ruta_con), p)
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
        self._vistas = {"rates": est.rates, "rfc": neu.rfc, "w": syn.w}
        self._arch_i = device.get_array_filename(mon.variables["i"])
        self._arch_t = device.get_array_filename(mon.variables["t"])
        # Pesos originales (en volts), para construir variantes silenciadas.
        df_con = pd.read_parquet(self.ruta_con, columns=["Presynaptic_Index", "Excitatory x Connectivity"])
        self._pre = df_con["Presynaptic_Index"].to_numpy()
        self._w_base = df_con["Excitatory x Connectivity"].to_numpy() * float(p["w_syn"])

    # ------------------------------------------------------------------ args
    def _arg(self, nombre, valor) -> str:
        from brian2 import Hz, second, volt

        unidad = {"rates": Hz, "rfc": second, "w": volt}[nombre]
        nombre_var, cadena, archivo, arr = self._dev._prepare_variableview_run_arg(self._vistas[nombre], valor * unidad)
        if archivo:
            ruta = self.dir / "static_arrays" / archivo
            ruta.parent.mkdir(parents=True, exist_ok=True)
            if not ruta.exists():
                tmp = ruta.with_suffix(f".{os.getpid()}.tmp")
                arr.tofile(tmp)
                tmp.replace(ruta)
        return f"{nombre_var}={cadena}"

    def preparar(self, tasas_hz: dict, silenciar=()) -> list[str]:
        """Argumentos de línea de comandos para un ensayo.

        tasas_hz: {flywire_id: Hz} para las neuronas candidatas (las demás a 0).
        silenciar: IDs cuyas sinapsis de salida se ponen a 0 (como `model.silence`).
        """
        rates = np.zeros(len(self.candidatos))
        rfc = np.full(self.n_neuronas, float(self.params["t_rfc"]))
        pos = {c: k for k, c in enumerate(self.candidatos)}
        for f, r in tasas_hz.items():
            if f not in pos:
                raise KeyError(f"La neurona {f} no es candidata a estímulo en este build")
            rates[pos[f]] = float(r)
            rfc[self.fly2i[f]] = 0.0  # igual que model.poi
        args = [self._arg("rates", rates), self._arg("rfc", rfc)]
        if silenciar:
            w = self._w_base.copy()
            w[np.isin(self._pre, [self.fly2i[int(f)] for f in silenciar])] = 0.0
            args.append(self._arg("w", w))
        return args

    # ------------------------------------------------------------------ run
    def correr(self, args: list[str], semilla: int, etiqueta: str) -> dict[int, np.ndarray]:
        """Ejecuta un ensayo y devuelve {índice_brian: tiempos de spike [s]}."""
        dir_res = self.dir / "res" / etiqueta
        dir_res.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TESEO_SEMILLA=str(int(semilla) % (2**32)))
        r = subprocess.run(["./main", "--results_dir", str(dir_res) + "/", *args], cwd=self.dir, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"El binario falló ({r.returncode}): {r.stderr[-2000:]}")
        i = np.fromfile(dir_res / self._arch_i, dtype=np.int32)
        t = np.fromfile(dir_res / self._arch_t, dtype=np.float64)
        shutil.rmtree(dir_res, ignore_errors=True)
        orden = np.argsort(i, kind="stable")
        i, t = i[orden], t[orden]
        unicos, inicio = np.unique(i, return_index=True)
        return {int(u): tt for u, tt in zip(unicos, np.split(t, inicio[1:]))}

    def correr_lote(self, trabajos: list[tuple[list[str], int, str]], n_proc: int) -> list[dict]:
        """Corre muchos ensayos en paralelo (un proceso del binario por ensayo)."""
        with ThreadPoolExecutor(max_workers=n_proc) as ex:
            return list(ex.map(lambda tr: self.correr(*tr), trabajos))

