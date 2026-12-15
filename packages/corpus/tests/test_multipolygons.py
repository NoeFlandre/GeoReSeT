import json

import polars as pl
import pyarrow.parquet as pq
import pytest
import shapely

from pampa_corpus import multipolygons
from pampa_corpus.build.write import write_table

SQUARE = shapely.box(0, 0, 1, 1)
POLYGON = shapely.to_wkb(SQUARE)
MULTIPOLYGON = shapely.to_wkb(shapely.MultiPolygon([SQUARE, shapely.box(2, 0, 3, 1)]))
OLD_GEO = {
    "version": "1.1.0",
    "primary_column": "geometry",
    "columns": {"geometry": {"encoding": "WKB", "geometry_types": []}},
}
FOOTER = {b"geo": json.dumps(OLD_GEO).encode(), b"code_commit": b"c"}


def _write(path, geometries):
    frame = pl.DataFrame({"polygon_id": [f"way/{i}" for i in range(len(geometries))], "geometry": geometries})
    return write_table(frame.to_arrow().replace_schema_metadata(FOOTER), path, row_group_size=3)


def test_rewrite_file_wraps_polygons_and_keeps_everything_else(tmp_path, monkeypatch):
    monkeypatch.setattr(multipolygons, "SHAPE_ROW_GROUP", 2)
    src = _write(tmp_path / "in" / "train-00000-of-00001.parquet", [MULTIPOLYGON, POLYGON, MULTIPOLYGON])
    out = multipolygons.rewrite_file(src, tmp_path / "out")
    assert out == tmp_path / "out" / "train-00000-of-00001.parquet"
    old, new = pq.read_table(src), pq.read_table(out)
    assert new.schema.equals(old.schema)  # names and types; the footer is checked below
    assert new["polygon_id"].equals(old["polygon_id"])
    geometries = new["geometry"].to_pylist()
    assert [geometries[0], geometries[2]] == [MULTIPOLYGON, MULTIPOLYGON]
    assert shapely.from_wkb(geometries[1]).equals_exact(shapely.MultiPolygon([SQUARE]), 0)
    footer = new.schema.metadata
    assert footer[b"code_commit"] == b"c"
    assert json.loads(footer[b"geo"])["columns"]["geometry"]["geometry_types"] == ["MultiPolygon"]
    meta = pq.ParquetFile(out).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [2, 1]
    assert meta.row_group(0).column(1).has_offset_index  # the Hub viewer reads one page, not a whole group


@pytest.mark.parametrize(
    "copy",
    [
        lambda geometries: geometries[:-1],  # a row lost
        lambda geometries: [MULTIPOLYGON, MULTIPOLYGON, MULTIPOLYGON],  # the polygon replaced, not wrapped
        lambda geometries: [geometries[0], geometries[1], POLYGON],  # a multipolygon changed
    ],
    ids=["count", "wrapped", "kept"],
)
def test_rewrite_file_refuses_a_copy_that_differs(tmp_path, monkeypatch, copy):
    src = _write(tmp_path / "in" / "a.parquet", [MULTIPOLYGON, POLYGON, MULTIPOLYGON])
    real = multipolygons.write_table

    def broken(table, path, **options):
        geometries = copy(table["geometry"].to_pylist())
        ids = table["polygon_id"].to_pylist()[: len(geometries)]
        frame = pl.DataFrame({"polygon_id": ids, "geometry": geometries})
        return real(frame.to_arrow().replace_schema_metadata(table.schema.metadata), path, **options)

    monkeypatch.setattr(multipolygons, "write_table", broken)
    with pytest.raises(ValueError, match=r"^a\.parquet: the rewritten file differs from its source$"):
        multipolygons.rewrite_file(src, tmp_path / "out")


def test_run_opens_a_pull_request_with_the_rewritten_shapes_of_pinned_main(tmp_path, monkeypatch):
    remote = ["polygons/shapes/train-00000-of-00002.parquet", "polygons/shapes/train-00001-of-00002.parquet"]
    monkeypatch.setattr(multipolygons.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(multipolygons.hub, "list_files", lambda repo, rev: frozenset([*remote, "README.md"]))

    def snapshot(repo, rev, dest, patterns):
        assert (repo, rev, patterns) == ("me/data", "abc", remote)
        _write(dest / remote[0], [POLYGON])
        _write(dest / remote[1], [MULTIPOLYGON])
        return dest

    monkeypatch.setattr(multipolygons.hub, "snapshot", snapshot)
    opened, commits = [], []
    monkeypatch.setattr(multipolygons.hub, "open_pull_request", lambda *args: opened.append(args) or 9)
    monkeypatch.setattr(multipolygons.hub, "add_to_pr", lambda *args: commits.append(args))
    monkeypatch.setattr(multipolygons, "say", lambda *parts: None)
    assert multipolygons.run("me/data", tmp_path) == 9
    assert opened == [("me/data", "polygons/shapes: MultiPolygons only, in row groups the viewer reads")]
    ((repo, pr, files, message),) = commits
    assert (repo, pr) == ("me/data", 9)
    assert files == {name: tmp_path / "out" / name for name in remote}
    assert message == (
        "polygons/shapes: each Polygon as a one-part MultiPolygon, declared in the GeoParquet footer;"
        " row groups of 10,000 rows and a page index, for the Hub viewer"
    )
