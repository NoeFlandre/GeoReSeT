"""E0 step 2: one AlphaEarth Foundations (AEF) vector per place, from the 2021 annual layer.

Polygons and a year in, unit vectors out. The layer is published as Cloud-Optimised GeoTIFFs, one per
UTM-zone tile of 8192 by 8192 pixels of 10 m, 64 int8 bands, south-up; the published ``aef_index``
GeoParquet names each tile's file, zone and WGS84 footprint. The files are read over HTTPS from the Source
Cooperative mirror (``SOURCE``, no credentials), one window per raster block the polygon covers, or from
any folder laid out the same way.

The rules, per place:

- pixels: every pixel whose centre lies inside the polygon, the rule of ``labelling.polygon_shares``. A
  polygon over two zones takes the pixels of each zone's tiles inside that zone only, so the tiles that
  reach past their zone's edge never count a pixel twice;
- none inside: the pixel under the polygon's centroid (``method = centroid``);
- more than ``MAX_PIXELS`` inside: a sample of ``MAX_PIXELS`` of them, seeded (``method = sampled``);
- dequantised as ``(v / 127.5) ** 2 * sign(v)``; a pixel with ``-128`` (NoData) in any band is dropped;
- combined: each pixel's vector scaled to unit length, summed, the sum divided by its length.
  ``coherence`` is the length of the mean unit vector before that division: 1 when every pixel agrees;
- a place whose pixels are more than ``MAX_NODATA_SHARE`` NoData is dropped, and counted.

The places are worked through one UTM zone (of their point) at a time, each zone written as one part,
``aef_2021/part-<zone>.parquet`` with the counts of what was dropped beside it (``part-<zone>.json``); a
rerun skips the zones already written.
"""

from __future__ import annotations

import functools
import json
import math
import shutil
import time
import urllib.request
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from georeset_common.log import say
from georeset_common.tracking import untracked

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.chunks import map_chunks, parts

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from georeset_common.tracking import Log
    from rasterio.io import DatasetReader
    from rasterio.windows import Window
    from shapely.geometry import Point
    from shapely.geometry.base import BaseGeometry

YEAR = 2021
# AEF annual v1 on Source Cooperative: the mirror of gs://alphaearth_foundations/satellite_embedding/v1/annual
# (provider-pays), served over plain HTTPS. Licence CC-BY 4.0.
SOURCE = "https://data.source.coop/tge-labs/aef/v1/annual"
INDEX_FILE = "aef_index.parquet"
FOLDER = f"aef_{YEAR}"
BANDS = 64
NODATA = -128
SCALE = 127.5
MAX_PIXELS = 10_000
MAX_NODATA_SHARE = 0.5
SEED = settings.SEED
POLYGON, SAMPLED, CENTROID = "polygon", "sampled", "centroid"
COLUMNS = ("polygon_id", "aef", "n_pixels", "method", "coherence", "nodata_share")
SCHEMA = {
    "polygon_id": pl.String,
    "aef": pl.Array(pl.Float32, BANDS),
    "n_pixels": pl.Int64,
    "method": pl.String,
    "coherence": pl.Float64,
    "nodata_share": pl.Float64,
}
# What each zone's places came to, in the order of the part's counts file.
COUNTS = ("places", "kept", "centroid", "sampled", "too_much_nodata", "no_pixel")
WGS84 = "EPSG:4326"
# A polygon is densified to this step (about 100 m) before it is projected, so its edges (the zone's
# meridian among them) follow the projection.
DENSIFY_DEGREES = 0.001
# GDAL over HTTP: no directory listing on open, neighbouring ranges merged into one request, retries.
# The files are band-interleaved, so a window pulls 64 band blocks: GDAL_NUM_THREADS fetches them in
# parallel, over one multiplexed HTTP/2 connection, instead of one round trip after another (10 to 13
# times faster across the Atlantic, NoeFlandre/GeoReSeT-Corpus-Assessment#136).
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_NUM_THREADS": "ALL_CPUS",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
}
_NO_PIXEL = np.empty((0, BANDS), dtype=np.int8)


@dataclass(frozen=True)
class Tile:
    """One file of the layer: its GDAL path, its UTM zone (``31N``) and its WGS84 footprint."""

    path: str
    zone: str
    footprint: BaseGeometry


@dataclass(frozen=True)
class Place:
    """One polygon (WGS84) and the tiles whose footprint's bounding box meets its own."""

    polygon_id: str
    geometry: BaseGeometry
    tiles: tuple[Tile, ...]


@dataclass(frozen=True)
class Vector:
    """One place's vector (64 float32, unit length; None when every pixel is NoData) and how it was read."""

    aef: np.ndarray | None
    n_pixels: int
    method: str
    coherence: float
    nodata_share: float


def part_file(zone: str) -> str:
    """Return the name of a zone's part: ``part-<zone>.parquet``."""
    return f"part-{zone}.parquet"


def _counts_file(zone: str) -> str:
    return f"part-{zone}.json"


def utm_zone(lon: float, lat: float) -> str:
    """Return the UTM zone of a WGS84 point as the index names it: number, then ``N`` or ``S``."""
    number = min(int((lon + 180) // 6), 59) + 1
    return f"{number}{'N' if lat >= 0 else 'S'}"


def _zone_band(zone: str) -> BaseGeometry:
    from shapely.geometry import box  # noqa: PLC0415

    west = (int(zone[:-1]) - 1) * 6 - 180
    south, north = (0, 90) if zone.endswith("N") else (-90, 0)
    return cast("BaseGeometry", box(west, south, west + 6, north))  # pragma: no mutate (types only)


def dequantise(values: np.ndarray) -> np.ndarray:
    """Return the vectors of int8 pixels ``(n, 64)``: ``(v / 127.5) ** 2 * sign(v)``, NaN rows for NoData.

    A pixel with ``NODATA`` in any band is NoData in all 64.
    """
    scaled = values.astype(np.float32) / np.float32(SCALE)
    vectors = scaled * scaled * np.sign(scaled)
    vectors[(values == NODATA).any(axis=1)] = np.nan
    return vectors


def combine(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the re-normalised sum of the pixels' unit vectors, and the length of their mean (coherence)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    total = (vectors / np.where(norms > 0, norms, 1)).sum(axis=0)
    length = float(np.linalg.norm(total))
    return (total / length).astype(np.float32), length / len(vectors)


def tile_path(source: str, path: str) -> str:
    """Return the GDAL path of an index ``path`` (``.../<year>/<zone>/<file>``) under ``source``.

    A URL is read through ``/vsicurl/``; anything else is a local folder.
    """
    relative = "/".join(path.rsplit("/", 3)[1:])
    return f"/vsicurl/{source}/{relative}" if "://" in source else f"{source}/{relative}"


def fetch_index(source: str, folder: Path) -> Path:
    """Return the local index of ``source``: downloaded into ``folder`` once, or read in place if local."""
    if "://" not in source:
        return Path(source) / INDEX_FILE
    target = folder / INDEX_FILE
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f".{INDEX_FILE}"
        url = f"{source}/{INDEX_FILE}"
        with urllib.request.urlopen(url, timeout=600) as response, partial.open("wb") as out:  # noqa: S310 (the AEF source, an option)
            shutil.copyfileobj(response, out)
        partial.rename(target)
    return target


def read_index(path: Path, source: str, year: int = YEAR) -> list[Tile]:
    """Return the tiles of ``year`` in the index at ``path``, their files under ``source``."""
    import shapely  # noqa: PLC0415

    table = pl.scan_parquet(path).filter(pl.col("year") == year).select("path", "utm_zone", "geom").collect()
    footprints = shapely.from_wkb(table["geom"].to_list())
    return [
        Tile(tile_path(source, name), zone, footprint)
        for name, zone, footprint in zip(table["path"], table["utm_zone"], footprints, strict=True)
    ]


def with_geometry(places: pl.DataFrame, shapes: pl.DataFrame) -> pl.DataFrame:
    """Add each place's WKB ``geometry`` from the corpus' ``shapes``, keeping the places' order."""
    table = places.join(shapes.select("polygon_id", "geometry"), on="polygon_id", maintain_order="left")
    if table.height != places.height:
        raise ValueError(f"{places.height - table.height} places have no polygon in the shapes")
    return table


def plan_places(places: pl.DataFrame, tiles: Sequence[Tile]) -> dict[str, list[Place]]:
    """Group the places (``polygon_id``, ``lat``, ``lon``, WKB ``geometry``) by the UTM zone of their point.

    Each place lists the tiles near it; within a zone the places are ordered by their first tile, so a
    process reads one tile's places together.
    """
    import shapely  # noqa: PLC0415

    geometries = shapely.from_wkb(places["geometry"].to_list())
    near = _near_tiles(geometries, tiles)
    zones = [utm_zone(lon, lat) for lon, lat in zip(places["lon"], places["lat"], strict=True)]
    order = sorted(range(places.height), key=lambda row: (zones[row], near[row][:1], row))
    plan: dict[str, list[Place]] = {}
    for row in order:
        place = Place(places["polygon_id"][row], geometries[row], tuple(tiles[index] for index in near[row]))
        plan.setdefault(zones[row], []).append(place)
    return plan


def _near_tiles(geometries: Iterable[BaseGeometry], tiles: Sequence[Tile]) -> list[list[int]]:
    """Return, per geometry, the tiles whose footprint's bounding box meets its own (so the centroid's)."""
    import shapely  # noqa: PLC0415

    geometries = list(geometries)
    found = shapely.STRtree([tile.footprint for tile in tiles]).query(geometries)
    near: list[list[int]] = [[] for _ in geometries]
    for row, tile in found.T.tolist():
        near[row].append(tile)
    return [sorted(indices) for indices in near]


def place_vectors(
    places: Sequence[Place], *, workers: int = 1, seed: int = SEED, max_pixels: int = MAX_PIXELS
) -> list[Vector | None]:
    """Return each place's vector, in order (None when no pixel lies under it), over ``workers`` processes."""
    chunks = [(list(places[part]), seed, max_pixels) for part in parts(len(places), workers)]
    return map_chunks(_vector_chunk, chunks, workers)


def _vector_chunk(chunk: tuple[list[Place], int, int]) -> list[Vector | None]:
    """Read the vectors of one chunk of places, each tile opened once."""
    import rasterio  # noqa: PLC0415

    places, seed, max_pixels = chunk
    with rasterio.Env(**GDAL_OPTIONS), ExitStack() as stack:

        @functools.cache
        def open_tile(path: str) -> DatasetReader:
            return stack.enter_context(rasterio.open(path))

        return [_place_vector(place, open_tile, seed, max_pixels) for place in places]


def _place_vector(
    place: Place, open_tile: Callable[[str], DatasetReader], seed: int, max_pixels: int
) -> Vector | None:
    pixels = np.concatenate(
        [_NO_PIXEL, *(_tile_pixels(place.geometry, tile, open_tile) for tile in place.tiles)]
    )
    if len(pixels) == 0:
        pixel = _centroid_pixel(place.geometry.centroid, place.tiles, open_tile)
        return None if pixel is None else _summarise(pixel, CENTROID)
    if len(pixels) > max_pixels:
        chosen = np.sort(np.random.default_rng(seed).choice(len(pixels), max_pixels, replace=False))
        return _summarise(pixels[chosen], SAMPLED)
    return _summarise(pixels, POLYGON)


def _summarise(pixels: np.ndarray, method: str) -> Vector:
    vectors = dequantise(pixels)
    valid = ~np.isnan(vectors[:, 0])
    nodata_share = 1 - float(valid.mean())
    if not valid.any():
        return Vector(None, 0, method, 0.0, nodata_share)
    aef, coherence = combine(vectors[valid])
    return Vector(aef, int(valid.sum()), method, coherence, nodata_share)


def _tile_pixels(geometry: BaseGeometry, tile: Tile, open_tile: Callable[[str], DatasetReader]) -> np.ndarray:
    """Return the pixels ``(n, 64)`` of ``tile`` whose centres lie in ``geometry``, within the tile's zone."""
    part = geometry.intersection(_zone_band(tile.zone))
    if part.is_empty or not tile.footprint.intersects(part):
        return _NO_PIXEL
    src = open_tile(tile.path)
    local = _project(part, src.crs)
    blocks = [_block_pixels(local, src, block) for block in _blocks(local.bounds, src)]
    return np.concatenate([_NO_PIXEL, *blocks])


def _project(geometry: BaseGeometry, crs: object) -> BaseGeometry:
    import shapely  # noqa: PLC0415
    from rasterio.warp import transform_geom  # noqa: PLC0415
    from shapely.geometry import mapping, shape  # noqa: PLC0415

    projected = shape(transform_geom(WGS84, crs, mapping(shapely.segmentize(geometry, DENSIFY_DEGREES))))
    return cast("BaseGeometry", projected)  # pragma: no mutate (types only)


def _blocks(bounds: tuple[float, float, float, float], src: DatasetReader) -> list[Window]:
    """Return the windows of the raster's blocks that the projected ``bounds`` cover, cut to the bounds."""
    from rasterio.windows import Window  # noqa: PLC0415

    (row0, row1), (col0, col1) = _pixel_range(bounds, src)
    height, width = src.block_shapes[0]
    return [
        Window.from_slices(
            (max(row, row0), min(row + height, row1)), (max(col, col0), min(col + width, col1))
        )
        for row in range(row0 - row0 % height, row1, height)
        for col in range(col0 - col0 % width, col1, width)
    ]


def _pixel_range(
    bounds: tuple[float, float, float, float], src: DatasetReader
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the rows and columns (start, end) of the pixels under ``bounds``, cut to the raster.

    Computed from the corners, so a south-up raster (as the AEF files are) reads as any other.
    """
    west, south, east, north = bounds
    inverse = ~src.transform
    corners = [inverse @ (x, y) for x in (west, east) for y in (south, north)]
    cols = [float(col) for col, _ in corners]
    rows = [float(row) for _, row in corners]
    height, width = int(src.height), int(src.width)
    row_range = (max(0, math.floor(min(rows))), min(height, math.ceil(max(rows))))
    col_range = (max(0, math.floor(min(cols))), min(width, math.ceil(max(cols))))
    return row_range, col_range


def _block_pixels(local: BaseGeometry, src: DatasetReader, block: Window) -> np.ndarray:
    """Return the pixels of one block whose centres lie in ``local``; a block with none is not read."""
    from rasterio.features import geometry_mask  # noqa: PLC0415

    shape = (int(block.height), int(block.width))
    inside = geometry_mask([local], out_shape=shape, transform=src.window_transform(block), invert=True)
    if not inside.any():
        return _NO_PIXEL
    return src.read(window=block)[:, inside].T


def _centroid_pixel(
    point: Point, tiles: Iterable[Tile], open_tile: Callable[[str], DatasetReader]
) -> np.ndarray | None:
    """Return the pixel ``(1, 64)`` under ``point`` in the first tile that holds it, or None."""
    covering = [tile for tile in tiles if tile.footprint.covers(point)]
    pixels = (_pixel_at(point, open_tile(tile.path)) for tile in covering)
    return next(filter(_found, pixels), None)


def _found(pixel: np.ndarray | None) -> bool:
    return pixel is not None


def _pixel_at(point: Point, src: DatasetReader) -> np.ndarray | None:
    from rasterio.warp import transform  # noqa: PLC0415
    from rasterio.windows import Window  # noqa: PLC0415

    xs, ys = transform(WGS84, src.crs, [point.x], [point.y])
    col, row = (math.floor(value) for value in ~src.transform @ (xs[0], ys[0]))
    if not (0 <= col < src.width and 0 <= row < src.height):
        return None
    return src.read(window=Window.from_slices((row, row + 1), (col, col + 1))).reshape(1, BANDS)


KEPT, TOO_MUCH_NODATA, NO_PIXEL = "kept", "too_much_nodata", "no_pixel"


def keep(polygon_ids: Sequence[str], vectors: Sequence[Vector | None]) -> tuple[pl.DataFrame, dict[str, int]]:
    """Return the part of the places kept (``COLUMNS``) and what the places came to (``COUNTS``).

    A place is kept when it has a vector and at most ``MAX_NODATA_SHARE`` of its pixels are NoData.
    """
    rows = _kept_rows(polygon_ids, vectors)
    methods = Counter(row[3] for row in rows)
    outcomes = Counter(_fate(vector) for vector in vectors)
    counts = {
        "places": len(vectors),
        KEPT: outcomes[KEPT],
        CENTROID: methods[CENTROID],
        SAMPLED: methods[SAMPLED],
        TOO_MUCH_NODATA: outcomes[TOO_MUCH_NODATA],
        NO_PIXEL: outcomes[NO_PIXEL],
    }
    return pl.DataFrame(rows, schema=SCHEMA, orient="row"), counts


def _kept_rows(polygon_ids: Sequence[str], vectors: Sequence[Vector | None]) -> list[tuple[object, ...]]:
    pairs = zip(polygon_ids, vectors, strict=True)
    return [
        (name, v.aef, v.n_pixels, v.method, v.coherence, v.nodata_share)
        for name, v in pairs
        if v is not None and v.nodata_share <= MAX_NODATA_SHARE
    ]


def _fate(vector: Vector | None) -> str:
    if vector is None:
        return NO_PIXEL
    return TOO_MUCH_NODATA if vector.nodata_share > MAX_NODATA_SHARE else KEPT


def sample_zones(
    plan: Mapping[str, Sequence[Place]],
    folder: Path,
    *,
    workers: int = 1,
    seed: int = SEED,
    max_pixels: int = MAX_PIXELS,
    log: Log = untracked,
) -> dict[str, dict[str, int]]:
    """Write one part per zone of ``plan`` into ``folder``, skipping those written; return the new counts.

    After each zone, ``log`` gets the places done so far, the zone's places per second, and the share of its
    places read at their centroid and of NoData pixels (mean over its places with a pixel).
    """
    folder.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    done = 0
    for zone, places in sorted(plan.items()):
        done += len(places)
        if (folder / part_file(zone)).is_file():
            say(f"{zone}: done already")
            continue
        started = time.monotonic()
        vectors = place_vectors(places, workers=workers, seed=seed, max_pixels=max_pixels)
        counts[zone] = _write_zone(folder, zone, [place.polygon_id for place in places], vectors)
        rate = len(places) / max(time.monotonic() - started, 1e-9)
        log(_metrics(done, rate, counts[zone], vectors))
        say(f"{zone}: " + _describe(counts[zone]) + f", {rate:.1f} places/s")
    return counts


def _write_zone(
    folder: Path, zone: str, polygon_ids: list[str], vectors: list[Vector | None]
) -> dict[str, int]:
    table, counts = keep(polygon_ids, vectors)
    (folder / _counts_file(zone)).write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    partial = folder / f".{part_file(zone)}"
    table.write_parquet(partial)
    partial.rename(folder / part_file(zone))
    return counts


def _metrics(
    done: int, rate: float, counts: Mapping[str, int], vectors: list[Vector | None]
) -> dict[str, float]:
    shares = [vector.nodata_share for vector in vectors if vector is not None]
    return {
        "places_done": done,
        "places_per_s": rate,
        "centroid_share": counts["centroid"] / counts["places"],
        "nodata_share": sum(shares) / max(len(shares), 1),
    }


def _describe(counts: Mapping[str, int]) -> str:
    return (
        f"{counts['kept']:,} of {counts['places']:,} kept ({counts['centroid']:,} at the centroid, "
        f"{counts['sampled']:,} sampled), {counts['too_much_nodata']:,} over the NoData limit, "
        f"{counts['no_pixel']:,} without a pixel"
    )


def total_counts(folder: Path) -> dict[str, int]:
    """Return the counts (``COUNTS``) summed over every zone written in ``folder``."""
    totals = dict.fromkeys(COUNTS, 0)
    for path in sorted(folder.glob(_counts_file("*"))):
        for name, count in json.loads(path.read_text(encoding="utf-8")).items():
            totals[name] += count
    return totals
