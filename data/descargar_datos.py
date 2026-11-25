"""Descarga los datos de conectividad de FlyWire que usa el modelo de Shiu et al.

Los archivos vienen del repositorio philshiu/Drosophila_brain_model, fijado
al mismo commit que el submódulo en external/. Se verifica el SHA-256 de cada
archivo para que todos trabajemos con exactamente los mismos datos.

Además descarga las anotaciones de neuronas de FlyWire (Schlegel et al. 2024),
que se usan para saber qué neuronas son motoras y descendentes.

Uso:
    python data/descargar_datos.py            # versión 630 (la del paper) + anotaciones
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

COMMIT_ANOT = "a83b2776d60d5764cef36b927f5f9679c16c47a2"
URL_ANOT = f"https://raw.githubusercontent.com/flyconnectome/flywire_annotations/{COMMIT_ANOT}/supplemental_files/"

DIR_DATOS = Path(__file__).resolve().parent
DIR_SUBMODULO = DIR_DATOS.parent / "external" / "Drosophila_brain_model"

ARCHIVOS = {
    "630": {
        "2023_03_23_completeness_630_final.csv": "e6b71e17671a9bdb05f55e4bc6774640a1418cb7a05125e0fc994ad40f9bfdfb",
        "2023_03_23_connectivity_630_final.parquet": "94db8c650533bc36ffa3223f2e62325d5648b8d6bd31c3a4e1c804628c7557b3",
    },
    "783": {
        "Completeness_783.csv": "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311",
        "Connectivity_783.parquet": "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347",
    },
    # IDs de la versión 783; ~76 % coincide con la 630 (neuronas no editadas entre versiones).
    "anotaciones": {
        "Supplemental_file1_neuron_annotations.tsv": "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd",
    },
}
URLS = {"630": URL_BASE, "783": URL_BASE, "anotaciones": URL_ANOT}


def _contenido_canonico(ruta: Path) -> bytes:
    """Bytes del archivo; en CSV se normaliza CRLF -> LF.

    En Windows, git (core.autocrlf) convierte los CSV del submódulo a CRLF, lo
    que cambia el hash sin cambiar los datos. Los hashes de ARCHIVOS son los
    del archivo original en GitHub (LF).
    """
    datos = ruta.read_bytes()
    return datos.replace(b"\r\n", b"\n") if ruta.suffix == ".csv" else datos


def sha256(ruta: Path) -> str:
    return hashlib.sha256(_contenido_canonico(ruta)).hexdigest()


def obtener(nombre: str, hash_esperado: str, url_base: str = URL_BASE) -> None:
    destino = DIR_DATOS / nombre
    if destino.is_file() and sha256(destino) == hash_esperado:
        print(f"[ok]        {nombre} (ya existe)")
        return

    origen_local = DIR_SUBMODULO / nombre
    if origen_local.is_file() and sha256(origen_local) == hash_esperado:
        destino.write_bytes(_contenido_canonico(origen_local))
        print(f"[copiado]   {nombre} (desde el submódulo)")
        return

    print(f"[descarga]  {nombre} ...", flush=True)
    tmp = destino.with_suffix(destino.suffix + ".part")
    with urllib.request.urlopen(url_base + nombre) as r, open(tmp, "wb") as f:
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

    grupos = ["630", "anotaciones"] + (["783"] if args.v783 else [])
    for g in grupos:
        for nombre, h in ARCHIVOS[g].items():
            obtener(nombre, h, URLS[g])


if __name__ == "__main__":
    main()
