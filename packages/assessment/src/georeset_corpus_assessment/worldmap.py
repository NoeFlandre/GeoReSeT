"""The maps of the dataset cards, in the look of every GeoReSeT map (``georeset_common.worldmap``).

Three maps, each framed around what it shows: the units per H3 cell of the sampling (resolution 5, about
250 km²), the places (OpenStreetMap polygons) of the sample, and the KNN split into neighbour and test
regions (resolution 2). The geometry is in ``geometry``; this module only draws, so it is not
mutation-tested. Matplotlib is imported only when drawing, so the GPU workers never need it.
"""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

import h3

from georeset_corpus_assessment.geometry import outline, polygon_rings
from georeset_corpus_assessment.pool import H3_RESOLUTION

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import polars as pl
    from georeset_common.worldmap import Shapes
    from shapely.geometry.base import BaseGeometry

    from georeset_corpus_assessment.geometry import Ring
    from georeset_corpus_assessment.identifiers import Cell


def draw(rows: pl.DataFrame, target: Path, unit: str = "sentence") -> Path:
    """Draw the map of the units (sentences or photos) per sampling cell, as PNG."""
    import numpy as np
    from georeset_common import worldmap

    counts = rows.group_by("cell").len().sort("cell")
    cells = np.array([h3.str_to_int(cell) for cell in counts["cell"]], np.uint64)
    label = (
        f"{unit.capitalize()}s per H3 cell (resolution {H3_RESOLUTION}), {rows.height:,} {unit}s. "
        f"Light grey: land with no {unit}."
    )
    rings = [outline(cell) for cell in counts["cell"]]
    return worldmap.counts_map(cells, counts["len"].to_numpy(), target, label, extent=_area(rings))


def draw_polygons(geometries: Sequence[BaseGeometry], target: Path) -> Path:
    """Draw the map of the places (OpenStreetMap polygons) of the sample, as PNG."""
    from georeset_common.worldmap import Shapes

    layer = Shapes(polygon_rings(geometries), "OpenStreetMap places")
    return _shapes([layer], target, f"The {len(geometries):,} places of the sample.")


def draw_split(train: Sequence[Cell], test: Sequence[Cell], target: Path) -> Path:
    """Draw the map of the neighbour and test regions of the KNN split, as PNG."""
    from georeset_common.worldmap import ORANGE, Shapes

    layers = [
        Shapes([outline(cell) for cell in train], "Neighbours"),
        Shapes([outline(cell) for cell in test], "Test", ORANGE),
    ]
    return _shapes(layers, target, "Neighbour and test regions of the KNN split (H3 resolution 2).")


def _shapes(layers: Sequence[Shapes], target: Path, text: str) -> Path:
    from georeset_common import worldmap

    extent = _area(list(chain.from_iterable(layer.rings for layer in layers)))
    return worldmap.shapes_map(layers, target, text, extent=extent)


def _area(rings: Sequence[Ring]) -> tuple[float, float, float, float]:
    """The region around the rings, as ``georeset_common.worldmap.area`` frames it."""
    from georeset_common.worldmap import area

    lons, lats = zip(*chain.from_iterable(rings), strict=True)
    return area(lons, lats)
