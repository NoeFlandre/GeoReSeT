"""The maps of the dataset cards, all drawn by one function in one design.

Land outlines come from Natural Earth (public domain), shipped with the
package. Every map is a plate carrée frame with the 2:1 shape of the world,
so all images have the same size: a title above, the shapes over the land,
and a key (legend or colour bar) below. Three maps use it: the units per H3
cell of the sampling (resolution 5, about 250 km²), the places (OpenStreetMap
polygons) of the sample, and the KNN split into neighbour and test regions
(resolution 2). Shapes that cross the antimeridian are drawn on both sides of
it, so they never stretch into bands across the globe.
Matplotlib is imported only when drawing, so the GPU workers never need it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from itertools import chain, pairwise
from typing import TYPE_CHECKING, Any, cast

import h3

from georeset_corpus_assessment.pool import H3_RESOLUTION

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import polars as pl
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from shapely.geometry.base import BaseGeometry

    from georeset_corpus_assessment.identifiers import Cell

LAND_FILE = "assets/ne_110m_land.geojson"  # Natural Earth 5.1.2, public domain
Ring = list[tuple[float, float]]
MARGIN = 3.0
HALF_TURN, TURN = 180.0, 360.0
WORLD = (-HALF_TURN, HALF_TURN, -90.0, 90.0)
# The figure, in inches: the map takes the full width at the 2:1 shape of the
# world, with a band for the title above it and one for the key below it.
WIDTH, HEIGHT, TITLE_BAND, KEY_BAND = 12.0, 7.6, 0.5, 1.1
# The dark style of the GeoReSeT maps, also used by the quality figures.
BACKGROUND = "#0b0e14"
LAND = "#1b2130"
COAST = "#2e3648"
TEXT = "#d8dee9"
AMBER = "#ffb000"
MAGENTA = "#ff3d8b"
AMBER_RAMP = ("#7a4f00", AMBER, "#fff0c2")
ALPHA = 0.85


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


@dataclass(frozen=True)
class Layer:
    """Shapes of one kind: one flat colour named in the legend, or a colour ramp.

    With ``values``, each ring is coloured by its value on the amber ramp and the
    key is a colour bar labelled with ``name``.
    """

    rings: list[Ring]
    name: str
    colour: str = AMBER
    values: Sequence[float] | None = None


def plot(layers: Sequence[Layer], land: list[Ring], title: str, target: Path) -> Path:
    """Draw layers over the land, framed around them, as PNG: every map's drawer."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    figure = plt.figure(figsize=(WIDTH, HEIGHT), dpi=150, facecolor=BACKGROUND)
    map_height = WIDTH / 2 / HEIGHT
    axes = figure.add_axes((0.0, KEY_BAND / HEIGHT, 1.0, map_height))
    axes.set_axis_off()
    coasts = _collection(land, LAND)
    coasts.set_edgecolor(COAST)
    axes.add_collection(coasts)
    collections = [_layer(layer) for layer in layers]
    for collection in collections:
        axes.add_collection(collection)
    west, east, south, north = frame(_area(layers))
    axes.set_xlim(west, east)
    axes.set_ylim(south, north)
    axes.set_aspect("equal")
    figure.text(
        0.5,
        1 - TITLE_BAND / 2 / HEIGHT,
        title,
        color=TEXT,
        fontsize=15,
        ha="center",
        va="center",
    )
    _key(figure, layers, collections)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, facecolor=BACKGROUND)
    plt.close(figure)
    return target


def _collection(rings: list[Ring], colour: str, alpha: float = 1.0, label: str = "") -> PolyCollection:
    """Return filled rings; edges take the fill so small shapes stay visible."""
    from matplotlib.collections import PolyCollection  # noqa: PLC0415

    return PolyCollection(
        rings,
        facecolors=colour,
        edgecolors="face",
        linewidths=0.3,
        alpha=alpha,
        label=label,
    )


def _layer(layer: Layer) -> PolyCollection:
    """Return a layer's shapes, each ring drawn on both sides of the antimeridian."""
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    values = [0.0] * len(layer.rings) if layer.values is None else layer.values
    pairs = _copies(layer.rings, values)
    collection = _collection([ring for ring, _ in pairs], layer.colour, ALPHA, layer.name)
    if layer.values is not None:
        collection.set_array([value for _, value in pairs])
        collection.set_clim(*count_limits(layer.values))
        collection.set_cmap(LinearSegmentedColormap.from_list("amber", AMBER_RAMP))
    return collection


def count_limits(values: Sequence[float]) -> tuple[float, float]:
    """Return the colour range of counts: from 1, and never a single value wide."""
    return 1, max(2, *values)


def _copies(rings: list[Ring], values: Sequence[float]) -> list[tuple[Ring, float]]:
    """Return every ring's antimeridian copies, each with the ring's value."""
    return [
        (copy, value) for ring, value in zip(rings, values, strict=True) for copy in antimeridian_copies(ring)
    ]


def _area(layers: Sequence[Layer]) -> tuple[float, float, float, float]:
    rings = chain.from_iterable(layer.rings for layer in layers)
    lons, lats = zip(*chain.from_iterable(rings), strict=True)
    return bounds(lons, lats)


def _key(figure: Figure, layers: Sequence[Layer], collections: list[PolyCollection]) -> None:
    """Draw the key below the map: a colour bar for a ramp, else a legend."""
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    ramp = next((layer for layer in layers if layer.values is not None), None)
    if ramp is not None:
        mapped = collections[layers.index(ramp)]
        bar_axes = figure.add_axes((0.3, 0.68 / HEIGHT, 0.4, 0.12 / HEIGHT))
        bar = figure.colorbar(
            mapped,
            cax=bar_axes,
            orientation="horizontal",
            ticks=MaxNLocator(integer=True),
        )
        bar.set_label(ramp.name, color=TEXT)
        bar.ax.tick_params(colors=TEXT)
        bar.outline.set_edgecolor(COAST)
        return
    legend = figure.legend(
        handles=collections,
        loc="center",
        bbox_to_anchor=(0.5, KEY_BAND / 2 / HEIGHT),
        ncols=len(collections),
        frameon=False,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)


def draw(rows: pl.DataFrame, land: list[Ring], target: Path, unit: str = "sentence") -> Path:
    """Draw the map of the units (sentences or photos) per sampling cell, as PNG."""
    outlines, counts = hexagons(rows)
    name = f"{unit.capitalize()}s per H3 cell (resolution {H3_RESOLUTION})"
    title = f"Where the {rows.height:,} {unit}s are"
    return plot([Layer(outlines, name, values=counts)], land, title, target)


def polygon_rings(geometries: Sequence[BaseGeometry]) -> list[Ring]:
    """Return the outer ring of every polygon part, as (lon, lat) points."""
    parts = [
        part
        for geometry in geometries
        for part in getattr(geometry, "geoms", [geometry])
        if part.geom_type == "Polygon"
    ]
    return [list(part.exterior.coords) for part in parts]


def draw_polygons(geometries: Sequence[BaseGeometry], land: list[Ring], target: Path) -> Path:
    """Draw the map of the places (OpenStreetMap polygons) of the sample, as PNG."""
    layer = Layer(polygon_rings(geometries), "OpenStreetMap places")
    title = f"The {len(geometries):,} places of the sample"
    return plot([layer], land, title, target)


def draw_split(train: Sequence[Cell], test: Sequence[Cell], land: list[Ring], target: Path) -> Path:
    """Draw the map of the neighbour and test regions of the KNN split, as PNG."""
    layers = [
        Layer([outline(cell) for cell in train], "Neighbours"),
        Layer([outline(cell) for cell in test], "Test", colour=MAGENTA),
    ]
    title = "Neighbour and test regions (H3 resolution 2)"
    return plot(layers, land, title, target)
