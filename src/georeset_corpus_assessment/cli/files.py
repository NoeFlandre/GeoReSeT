"""The files of a run root or a published folder that several commands read or write."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from georeset_corpus_assessment.record import RunRecord

SHAPES_FILE = "shapes.parquet"


def write_atomic(path: Path, text: str) -> None:  # pragma: no cover
    """Write ``text`` to ``path`` through a temporary file, so a reader never sees half of it."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def knn_pool(root: Path, columns: list[str] | None = None) -> pl.DataFrame:
    """Return the run's neighbour pool: its ``pool.parquet``, else its sample.

    The WorldCover sentence runs label only their sample, so it is their pool.
    """
    path = root / "pool.parquet"
    return pl.read_parquet(path if path.exists() else root / "order.parquet", columns=columns)


def read_shapes(root: Path) -> list[Any]:  # pragma: no cover
    """Return the polygons of the sample, when ``sample-shapes`` has kept them."""
    path = root / SHAPES_FILE
    if not path.exists():
        return []
    import shapely  # noqa: PLC0415

    return list(shapely.from_wkb(pl.read_parquet(path)["geometry"].to_list()))


def published_record(folder: Path) -> RunRecord:  # pragma: no cover
    """Return the record of a published folder, from its ``summary.json``."""
    written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return RunRecord(
        landuse=written["landuse"],
        task=written.get("task", "eunis"),
        unit=written.get("unit", "sentence"),
    )
