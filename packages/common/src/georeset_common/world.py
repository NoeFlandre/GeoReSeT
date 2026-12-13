"""The world maps of the dataset cards: land outlines, the Equal Earth projection and H3 cell outlines.

The land is Natural Earth's 1:110m land (version 5.1.2, public domain), shipped with the package. The
projection is Equal Earth (Šavrič, Patterson and Jenny, 2018), on a unit sphere. Needs the ``maps`` extra
(numpy, h3).
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any

import h3.api.basic_int as h3_int
import numpy as np

LAND = files("georeset_common").joinpath("assets/ne_110m_land.geojson")
LATITUDES = (-60, 85)  # the maps' latitude range: south of Patagonia to north of Greenland
# The H3 resolutions shared by the datasets: every card map and count is at MAP_RESOLUTION (cells of about
# 250 km²); the explorer Spaces open at EXPLORER_RESOLUTION (about 1,770 km², light to browse) and can show
# each of EXPLORER_RESOLUTIONS.
MAP_RESOLUTION = 5
EXPLORER_RESOLUTION = 4
EXPLORER_RESOLUTIONS = (2, 3, 4, 5, 6)
HALF_TURN = 180  # degrees of longitude: a ring wider than this crosses the antimeridian
_A1, _A2, _A3, _A4 = 1.340264, -0.081106, 0.000893, 0.003796
_M = np.sqrt(3) / 2

Ring = list[tuple[float, float]]


@cache
def land() -> dict[str, Any]:
    """The packaged land outlines, as a GeoJSON feature collection, read once."""
    return json.loads(LAND.read_text(encoding="utf-8"))


def land_rings(geojson: dict[str, Any] | None = None) -> list[Ring]:
    """The outer ring, as (lon, lat), of every polygon of a GeoJSON collection (by default the land)."""
    features = (geojson or land())["features"]
    return [ring for feature in features for ring in _outer_rings(feature["geometry"])]


def _outer_rings(geometry: dict[str, Any]) -> list[Ring]:
    """The outer ring of a Polygon, or of each polygon of a MultiPolygon."""
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [[tuple(point) for point in polygon[0]] for polygon in polygons]


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth coordinates of each (lon, lat) in degrees, on a unit sphere."""
    theta = np.arcsin(_M * np.sin(np.radians(lat)))
    t2 = theta**2
    t6 = t2**3
    x = np.radians(lon) * np.cos(theta) / (_M * (_A1 + 3 * _A2 * t2 + t6 * (7 * _A3 + 9 * _A4 * t2)))
    return x, theta * (_A1 + _A2 * t2 + t6 * (_A3 + _A4 * t2))


def cell_rings(cells: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Each H3 cell's projected outline, and the index of the cell each ring draws.

    A cell across ±180° gets a second ring on the other side of the map; the map's frame crops what lies
    outside.
    """
    rings, owners = [], []
    for i, cell in enumerate(cells):
        lat, lon = np.array(h3_int.cell_to_boundary(int(cell))).T
        if lon.max() - lon.min() > HALF_TURN:
            lon = np.where(lon < 0, lon + 360, lon)
            rings.append(np.column_stack(equal_earth(lon - 360, lat)))
            owners.append(i)
        rings.append(np.column_stack(equal_earth(lon, lat)))
        owners.append(i)
    return rings, np.array(owners, dtype=np.int64)
