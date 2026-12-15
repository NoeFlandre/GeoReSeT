"""Rewrite the published ``polygons/shapes`` files: MultiPolygons only, in row groups the Hub viewer reads.

``build.write.write_stream`` writes every new shapes table this way; this brings the published one in line
(issue #397). Each file keeps its name, rows, order, schema and other footer keys. Each Polygon becomes a
one-part MultiPolygon and the GeoParquet footer says ``"geometry_types": ["MultiPolygon"]``; every other
geometry keeps its bytes. Row groups shrink to SHAPE_ROW_GROUP rows, with a page index. Every rewritten file
is read back and checked against its source before any upload. The folder is read at the pinned ``main``
revision and committed in one commit to a new pull request, so nothing reaches ``main`` before review.

Run it on a node with about twice the folder's size (3 GB) free in its scratch directory:
    pampa-corpus multipolygons --work /tmp/multipolygons
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pampa_common.log import say

from pampa_corpus import hub
from pampa_corpus.build.write import SHAPE_ROW_GROUP, geo_metadata, multipolygons, write_table

FOLDER = "polygons/shapes"


def _wrapped(old: np.ndarray, new: np.ndarray) -> bool:
    """Whether each ``new`` WKB is its ``old`` one, or the one-part MultiPolygon of an ``old`` Polygon."""
    changed = np.flatnonzero(old != new)
    before, after = shapely.from_wkb(old[changed]), shapely.from_wkb(new[changed])
    polygons = shapely.get_type_id(before) == shapely.GeometryType.POLYGON
    return bool(
        polygons.all() and shapely.equals_exact(shapely.multipolygons(before[:, np.newaxis]), after, 0).all()
    )


def _declared(left: pa.Table, right: pa.Table, column: str) -> bool:
    """Whether ``right`` has the schema and other columns of ``left``, its footer declaring MultiPolygons."""
    schema = left.schema.with_metadata({**left.schema.metadata, **geo_metadata(column)})
    rest = left.drop_columns(column).equals(right.drop_columns(column))
    return bool(right.schema.equals(schema, check_metadata=True) and rest)


def _same(a: Path, b: Path) -> bool:
    """Whether ``b`` is ``a`` with its geometry column as MultiPolygons (``_wrapped``) and declared so."""
    left, right = pq.read_table(a), pq.read_table(b)
    column = json.loads(left.schema.metadata[b"geo"])["primary_column"]
    if left.num_rows != right.num_rows:
        return False
    old = np.array(left[column].to_pylist(), dtype=object)
    new = np.array(right[column].to_pylist(), dtype=object)
    return _declared(left, right, column) and _wrapped(old, new)


def rewrite_file(path: Path, out: Path) -> Path:
    """``path`` rewritten into ``out`` under the same name: MultiPolygons, groups of SHAPE_ROW_GROUP rows."""
    table = pq.read_table(path)
    column = json.loads(table.schema.metadata[b"geo"])["primary_column"]
    frame = pl.DataFrame(table)
    wrapped = frame.with_columns(multipolygons(frame[column])).to_arrow()
    footer = {**table.schema.metadata, **geo_metadata(column)}
    new = write_table(
        wrapped.replace_schema_metadata(footer), out / path.name, row_group_size=SHAPE_ROW_GROUP
    )
    if not _same(path, new):
        raise ValueError(f"{path.name}: the rewritten file differs from its source")
    return new


def run(repo: str, work: Path) -> int:
    """Rewrite every file of ``polygons/shapes`` of ``repo`` into a new pull request; returns its number."""
    rev, old, local = hub.download_folder(repo, FOLDER, work / "in")
    new = [rewrite_file(local / path, work / "out" / FOLDER) for path in old]
    pr = hub.open_pull_request(repo, f"{FOLDER}: MultiPolygons only, in row groups the viewer reads")
    message = (
        f"{FOLDER}: each Polygon as a one-part MultiPolygon, declared in the GeoParquet footer;"
        f" row groups of {SHAPE_ROW_GROUP:,} rows and a page index, for the Hub viewer"
    )
    hub.add_to_pr(repo, pr, {f"{FOLDER}/{path.name}": path for path in new}, message)
    say(f"rewrote {len(new)} files of {FOLDER} of {repo} at {rev} into pull request {pr}")
    return pr
