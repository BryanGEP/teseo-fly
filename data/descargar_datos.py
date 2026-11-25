"""Descarga los datos de conectividad de FlyWire que usa el modelo de Shiu et al.

Los archivos vienen del repositorio philshiu/Drosophila_brain_model, fijado
al mismo commit que el submódulo en external/. Se verifica el SHA-256 de cada
archivo para que todos trabajemos con exactamente los mismos datos.

Uso:
    python data/descargar_datos.py            # versión 630 (la del paper)
    python data/descargar_datos.py --v783     # agrega la versión pública 783

Si ya inicializaste el submódulo, los archivos se copian de ahí en vez de
descargarse.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

COMMIT = "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
URL_BASE = f"https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/{COMMIT}/"

DIR_DATOS = Path(__file__).resolve().parent
DIR_SUBMODULO = DIR_DATOS.parent / "external" / "Drosophila_brain_model"

ARCHIVOS = {
    "630": {
        "2023_03_23_completeness_630_final.csv": "479ed718404e7b1d898ee9a353410f481e6ed7694c30f579a7c2699f1c708a5d",
        "2023_03_23_connectivity_630_final.parquet": "94db8c650533bc36ffa3223f2e62325d5648b8d6bd31c3a4e1c804628c7557b3",
    },
    "783": {
        "Completeness_783.csv": "52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4",
        "Connectivity_783.parquet": "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347",
    },
}


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def obtener(nombre: str, hash_esperado: str) -> None:
    destino = DIR_DATOS / nombre
    if destino.is_file() and sha256(destino) == hash_esperado:
        print(f"[ok]        {nombre} (ya existe)")
        return

    origen_local = DIR_SUBMODULO / nombre
    if origen_local.is_file() and sha256(origen_local) == hash_esperado:
        shutil.copyfile(origen_local, destino)
        print(f"[copiado]   {nombre} (desde el submódulo)")
        return

    print(f"[descarga]  {nombre} ...", flush=True)
    tmp = destino.with_suffix(destino.suffix + ".part")
    with urllib.request.urlopen(URL_BASE + nombre) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if sha256(tmp) != hash_esperado:
        tmp.unlink()
        sys.exit(f"ERROR: el SHA-256 de {nombre} no coincide; descarga corrupta.")
    tmp.replace(destino)
    print(f"[ok]        {nombre}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v783", action="store_true", help="descargar también la versión 783 de FlyWire")
    args = ap.parse_args()

    versiones = ["630"] + (["783"] if args.v783 else [])
    for v in versiones:
        for nombre, h in ARCHIVOS[v].items():
            obtener(nombre, h)


if __name__ == "__main__":
    main()
