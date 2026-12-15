"""The data folder of the explorer, as ``pampa-corpus explorer-build`` writes it and the Space reads it.

``describe`` gives the shape of each file of a folder: Parquet columns and their types, array types and
dimensions, the manifest's keys. ``CONTRACT`` holds the shape both sides agree on. The package's tests check
the folder the builder writes against it, and the Space's tests check their fixture, so a change on one side
fails until the contract and the other side follow.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

CONTRACT = Path(__file__).with_name("data_contract.json")


def describe(folder: Path) -> dict:
    """The shape of each file of ``folder``, by file name."""
    shapes: dict = {}
    for path in sorted(folder.iterdir()):
        if path.suffix == ".parquet":
            shapes[path.name] = {name: str(kind) for name, kind in pl.read_parquet_schema(path).items()}
        elif path.suffix == ".npy":
            array = np.load(path, mmap_mode="r")
            shapes[path.name] = {"dtype": str(array.dtype), "ndim": array.ndim}
        elif path.suffix == ".json":
            shapes[path.name] = sorted(json.loads(path.read_text()))
        else:
            shapes[path.name] = "file"
    return shapes


def contract() -> dict:
    """The shape the builder writes and the Space reads."""
    return json.loads(CONTRACT.read_text())
