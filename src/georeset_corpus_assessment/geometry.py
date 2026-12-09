"""The geometry of the maps: land outlines, framing, H3 cells and antimeridian copies.

Land outlines come from Natural Earth (public domain), shipped with the package.
Shapes that cross the antimeridian are split into copies on both sides of it, so
they never stretch into bands across the globe. Drawing is in ``worldmap``.
"""

from __future__ import annotations

import json
from importlib.resources import files
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import h3

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl
    from shapely.geometry.base import BaseGeometry

    from georeset_corpus_assessment.identifiers import Cell

LAND_FILE = "assets/ne_110m_land.geojson"  # Natural Earth 5.1.2, public domain
Ring = list[tuple[float, float]]
MARGIN = 3.0
HALF_TURN, TURN = 180.0, 360.0
WORLD = (-HALF_TURN, HALF_TURN, -90.0, 90.0)


def load_land() -> list[Ring]:
    """Return the land outlines shipped with the package."""
    text = files(__package__).joinpath(LAND_FILE).read_text(encoding="utf-8")
    return land_rings(json.loads(text))


def land_rings(geojson: dict[str, Any]) -> list[Ring]:
    """Return the outer ring of every land polygon of a GeoJSON collection."""
    rings: list[Ring] = []
    for feature in geojson["features"]:
        geometry = feature["geometry"]
        polygons = (
            geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        )
        rings.extend([tuple(point) for point in polygon[0]] for polygon in polygons)
    return rings


def bounds(lons: Sequence[float], lats: Sequence[float]) -> tuple[float, float, float, float]:
    """Return the west, east, south and north limits around points, with a margin."""
    return (
        max(-180.0, min(lons) - MARGIN),
        min(180.0, max(lons) + MARGIN),
        max(-90.0, min(lats) - MARGIN),
        min(90.0, max(lats) + MARGIN),
    )


def frame(
    area: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Widen an area to the 2:1 shape of the world, keeping it on the globe."""
    west, east, south, north = area
    width, height = east - west, north - south
    if width < 2 * height:
        west, east = _centred(west, east, 2 * height, WORLD[:2])
    else:
        south, north = _centred(south, north, width / 2, WORLD[2:])
    return west, east, south, north


def _centred(low: float, high: float, size: float, limits: tuple[float, ...]) -> tuple[float, float]:
    """Return an interval of ``size`` around ``low, high``, moved inside ``limits``."""
    low = (low + high - size) / 2
    low = min(max(low, limits[0]), limits[1] - size)
    return low, low + size


def antimeridian_copies(ring: Ring) -> list[Ring]:
    """Return a ring as one or two copies that never jump across the antimeridian.

    A ring that crosses it (for example an H3 cell near Fiji) has longitudes that
    jump between +180 and -180; drawn as given, it is a band across the globe.
    Its points are unwrapped into one continuous ring past ±180, and a copy is
    shifted by 360 degrees so that both sides of the map show their half. A ring
    that circles a pole is kept as given, since unwrapping cannot close it.
    """
    unwrapped, turns = _unwrap(ring)
    west, east = min(unwrapped)[0], max(unwrapped)[0]
    if turns or -HALF_TURN <= west <= east <= HALF_TURN:
        return [ring]
    return [unwrapped, _shifted(unwrapped, -TURN if east > HALF_TURN else TURN)]


def _shifted(ring: Ring, shift: float) -> Ring:
    return [(lon + shift, lat) for lon, lat in ring]


def _unwrap(ring: Ring) -> tuple[Ring, float]:
    """Return a ring with no jump in longitude, and its offset once closed.

    Back at its first point, a ring around a pole has gone once round the globe:
    its offset is not zero.
    """
    closed = ring if ring[0] == ring[-1] else [*ring, ring[0]]
    unwrapped, offset = [closed[0]], 0.0
    for (previous, _), (lon, lat) in pairwise(closed):
        offset += TURN * ((previous - lon > HALF_TURN) - (lon - previous > HALF_TURN))
        unwrapped.append((lon + offset, lat))
    return unwrapped[: len(ring)], offset


def outline(cell: Cell) -> Ring:
    """Return the hexagon of an H3 cell as (lon, lat) points."""
    return [(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]


def hexagons(rows: pl.DataFrame) -> tuple[list[Ring], list[int]]:
    """Return the outline and sentence count of every H3 cell."""
    counts = rows.group_by("cell").len().sort("cell")
    sizes = counts["len"].to_list()
    outlines = [outline(cell) for cell in counts["cell"].to_list()]
    return outlines, cast("list[int]", sizes)  # pragma: no mutate (types only)


def count_limits(values: Sequence[float]) -> tuple[float, float]:
    """Return the colour range of counts: from 1, and never a single value wide."""
    return 1, max(2, *values)


def copies(rings: list[Ring], values: Sequence[float]) -> list[tuple[Ring, float]]:
    """Return every ring's antimeridian copies, each with the ring's value."""
    return [
        (copy, value) for ring, value in zip(rings, values, strict=True) for copy in antimeridian_copies(ring)
    ]


def polygon_rings(geometries: Sequence[BaseGeometry]) -> list[Ring]:
    """Return the outer ring of every polygon part, as (lon, lat) points."""
    parts = [
        part
        for geometry in geometries
        for part in getattr(geometry, "geoms", [geometry])
        if part.geom_type == "Polygon"
    ]
    return [list(part.exterior.coords) for part in parts]
