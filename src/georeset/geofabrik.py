"""Polygons of the raw OpenStreetMap input per H3 cell: the map of the Geofabrik extracts dataset.

The Corpus polygons come from the 386 Geofabrik extracts kept as ``EXTRACTS`` on the Hub. This module counts
every polygon in them, whether or not the Corpus kept it, with the polygon selection of the Corpus extraction
(``osmium export`` of polygon geometries, ``area_tags`` and ``linear_tags`` on, see ``OSMIUM_CONFIG``):

1. ``count`` (one Grid'5000 job per batch of extracts): each polygon's centroid, as its H3 cell, with its OSM
   type and id, in one Parquet file per extract;
2. ``cell_counts``: polygons per cell over all those files, each OSM object counted once (an object that
   crosses an extract's border is in several extracts), drawn with the Corpus map code.

    georeset geofabrik-count --out cells/ --shard 0 --shards 40
    georeset geofabrik-map --cells cells/ --out polygons_map.png
"""

import io
import subprocess
from collections.abc import Iterable, Iterator
from importlib.resources import files
from pathlib import Path
from typing import IO

import numpy as np
import polars as pl
import shapely
from georeset_common.log import say

from georeset import hub
from georeset.publish import figures, geo

EXTRACTS = "NoeFlandre/osm-geofabrik-raw-pbf-extracts"
EXTRACTS_REVISION = "v1.0"  # the snapshot the Corpus was built from (data identical to 9424ac4)
OSMIUM_CONFIG = files("georeset").joinpath("osmium-export.json")
CHUNK_BYTES = 1 << 26  # osmium's output is parsed 64 MiB at a time
OSM_TYPE = pl.Enum(["way", "relation"])  # an area is a closed way or a multipolygon relation
SCHEMA = {"osm_type": OSM_TYPE, "osm_id": pl.Int64, "cell": pl.UInt64}


def export_command(pbf: Path) -> list[str]:
    """``osmium export`` of every polygon of ``pbf``, as PostgreSQL COPY text on stdout."""
    return [
        "osmium", "export", str(pbf), "--output-format", "pg", "--config", str(OSMIUM_CONFIG),
        "--geometry-types", "polygon", "--output", "-",
    ]  # fmt: skip


def chunks(stream: IO[bytes], size: int = CHUNK_BYTES) -> Iterator[bytes]:
    """``stream`` in pieces of about ``size`` bytes, each ending at a line end."""
    rest = b""
    while block := stream.read(size):
        block = rest + block
        cut = block.rfind(b"\n") + 1
        rest = block[cut:]
        if cut:
            yield block[:cut]
    if rest:
        yield rest


def parse(chunk: bytes) -> pl.DataFrame:
    """The OSM type, id and centroid cell of each polygon in COPY rows: hex WKB, type, id, tags."""
    rows = pl.read_csv(
        io.BytesIO(chunk), separator="\t", has_header=False, quote_char=None,
        schema={"wkb": pl.String, "osm_type": OSM_TYPE, "osm_id": pl.Int64, "tags": pl.String},
    ).drop("tags")  # fmt: skip
    lon, lat = shapely.get_coordinates(shapely.centroid(shapely.from_wkb(rows["wkb"].to_numpy()))).T
    return rows.select("osm_type", "osm_id", cell=pl.Series(geo.h3_cells(lon, lat), dtype=pl.UInt64))


def count(pbf: Path, out: Path) -> int:
    """Write the cell of each polygon of ``pbf`` to ``out`` (Parquet); return the number of polygons."""
    with subprocess.Popen(export_command(pbf), stdout=subprocess.PIPE) as proc:  # noqa: S603  fixed arguments
        assert proc.stdout is not None  # noqa: S101  stdout=PIPE always sets it
        frames = [parse(chunk) for chunk in chunks(proc.stdout)]
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, export_command(pbf))
    cells = pl.concat(frames) if frames else pl.DataFrame(schema=SCHEMA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells.write_parquet(out)
    return cells.height


def stems(shard: int = 0, shards: int = 1) -> list[str]:
    """The extracts' names without ``.osm.pbf``, sorted, every ``shards``-th from ``shard``."""
    names = hub.list_files(EXTRACTS, hub.revision_of(EXTRACTS, EXTRACTS_REVISION))
    return sorted(name.removesuffix(".osm.pbf") for name in names if name.endswith(".osm.pbf"))[shard::shards]


def count_regions(stems: Iterable[str], out: Path, work: Path) -> None:
    """``count`` each extract ``<stem>.osm.pbf`` into ``out/<stem>.parquet``, skipping those already done.

    Each extract is downloaded into ``work`` and deleted once counted, so the node holds one at a time.
    """
    for stem in stems:
        target = out / f"{stem}.parquet"
        if target.exists():
            continue
        pbf = hub.download(EXTRACTS, f"{stem}.osm.pbf", EXTRACTS_REVISION, work)
        say(f"{stem}: {count(pbf, target):,} polygons")
        pbf.unlink()


def cell_counts(paths: Iterable[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Each H3 cell holding polygons and its number of distinct OSM objects (``osm_type``, ``osm_id``)."""
    counts = (
        pl.scan_parquet(list(paths))
        .unique(["osm_type", "osm_id"], keep="any")
        .group_by("cell")
        .agg(n=pl.len())
        .sort("cell")
        .collect(engine="streaming")
    )
    return counts["cell"].to_numpy(), counts["n"].to_numpy()


def draw(cells_dir: Path, path: Path) -> int:
    """The map of every polygon counted in ``cells_dir``; return the number of distinct polygons."""
    cells, values = cell_counts(sorted(cells_dir.glob("*.parquet")))
    figures.world_map(cells, values, path, "Polygons")
    return int(values.sum())
