"""E0 step 2: one AlphaEarth vector per place, from synthetic tiles laid out as the AEF COGs.

Three tiles of 32 by 32 pixels around the meridian 6°E at 45°N, south-up as the published COGs: ``A`` and
``B`` side by side in UTM zone 31N (``B`` west of ``A``), ``C`` in zone 32N over ``A``'s ground. Every pixel
of a tile holds the same quantised vector: ``e0`` in ``A``, ``e1`` in ``B``, ``-e2`` in ``C``; the southern
eight rows of ``B`` are NoData. ``A`` and ``C`` both reach past the meridian, as tiles of two zones do.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
import pytest
import rasterio
import shapely
from affine import Affine
from rasterio.warp import transform, transform_geom
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.alphaearth.aef import (
    BANDS,
    CENTROID,
    COLUMNS,
    COUNTS,
    FOLDER,
    INDEX_FILE,
    MAX_PIXELS,
    NODATA,
    POLYGON,
    SAMPLED,
    SOURCE,
    Tile,
    Vector,
    combine,
    dequantise,
    fetch_index,
    part_file,
    place_vectors,
    plan_places,
    read_index,
    sample_zones,
    tile_path,
    utm_zone,
    with_geometry,
)
from georeset_corpus_assessment.alphaearth.places import PLACES_FILE, SELECTION_FILE, SHAPES
from georeset_corpus_assessment.cli import alphaearth as alphaearth_cli
from test_command_output import TIME

if TYPE_CHECKING:
    from collections.abc import Mapping

LAT, LON = 45.0, 6.0
SIZE, BLOCK, PIXEL = 32, 16, 10.0
NODATA_ROWS = 8
WGS84 = "EPSG:4326"
ZONE_CRS = {"31N": "EPSG:32631", "32N": "EPSG:32632"}
E0, E1, E2 = (np.eye(BANDS, dtype=np.float32)[band] for band in range(3))


@dataclass(frozen=True)
class Grid:
    """Where the synthetic tiles lie: their folder (the source), index, and ``A``'s south-west corner."""

    source: Path
    tiles: list[Tile]
    west: float
    south: float


def _quantised(band: int, value: int) -> np.ndarray:
    data = np.zeros((BANDS, SIZE, SIZE), dtype=np.int8)
    data[band] = value
    return data


def _corner(zone: str) -> tuple[float, float]:
    """The south-west corner of the tile centred on (LON, LAT) in ``zone``, on the 10 m grid."""
    xs, ys = transform(WGS84, ZONE_CRS[zone], [LON], [LAT])
    half = SIZE * PIXEL / 2
    return float(round(xs[0] / PIXEL) * PIXEL - half), float(round(ys[0] / PIXEL) * PIXEL - half)


def _band(zone: str) -> BaseGeometry:
    west = (int(zone[:-1]) - 1) * 6 - 180
    return cast("BaseGeometry", box(west, 0, west + 6, 90))


def _project(geometry: BaseGeometry, source: str, target: str) -> BaseGeometry:
    return cast("BaseGeometry", shape(transform_geom(source, target, mapping(geometry))))


def _wgs84(utm: BaseGeometry) -> BaseGeometry:
    """A polygon given in zone 31N's coordinates, in WGS84."""
    return _project(shapely.segmentize(utm, 1.0), ZONE_CRS["31N"], WGS84)


def _write_tile(path: Path, zone: str, west: float, south: float, data: np.ndarray) -> BaseGeometry:
    """Write one south-up tile as the COGs are (int8, -128 NoData, tiled); return its WGS84 footprint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=SIZE,
        width=SIZE,
        count=BANDS,
        dtype="int8",
        crs=ZONE_CRS[zone],
        transform=Affine(PIXEL, 0, west, 0, PIXEL, south),
        nodata=NODATA,
        tiled=True,
        blockxsize=BLOCK,
        blockysize=BLOCK,
    ) as dst:
        dst.write(data)
    extent = shapely.segmentize(box(west, south, west + SIZE * PIXEL, south + SIZE * PIXEL), 1.0)
    return cast("BaseGeometry", _project(extent, ZONE_CRS[zone], WGS84).intersection(_band(zone)))


def _write_source(folder: Path) -> Grid:
    west, south = _corner("31N")
    west_c, south_c = _corner("32N")
    b = _quantised(1, 127)
    b[:, :NODATA_ROWS] = NODATA
    layout = [
        ("31N", "a.tiff", west, south, _quantised(0, 127)),
        ("31N", "b.tiff", west - SIZE * PIXEL, south, b),
        ("32N", "c.tiff", west_c, south_c, _quantised(2, -127)),
    ]
    rows = [
        {
            "path": f"s3://bucket/tge-labs/aef/v1/annual/2021/{zone}/{name}",
            "year": 2021,
            "utm_zone": zone,
            "geom": _write_tile(folder / "2021" / zone / name, zone, x, y, data).wkb,
        }
        for zone, name, x, y, data in layout
    ]
    # Another year's tile, never read: its file does not exist.
    rows.append({**rows[0], "path": "s3://bucket/tge-labs/aef/v1/annual/2020/31N/a.tiff", "year": 2020})
    pl.DataFrame(rows).write_parquet(folder / INDEX_FILE)
    return Grid(folder, read_index(folder / INDEX_FILE, str(folder)), west, south)


@pytest.fixture(scope="module")
def grid(tmp_path_factory: pytest.TempPathFactory) -> Grid:
    return _write_source(tmp_path_factory.mktemp("aef"))


def _utm_box(grid: Grid, columns: tuple[int, int], rows: tuple[int, int]) -> BaseGeometry:
    """A WGS84 polygon over the pixels of ``A`` (zone 31N) in ``columns`` and ``rows`` (end excluded).

    Columns below 0 are ``B``'s; rows count from the south. The edges lie on pixel edges, 5 m from the
    nearest centres.
    """
    utm = box(
        grid.west + columns[0] * PIXEL,
        grid.south + rows[0] * PIXEL,
        grid.west + columns[1] * PIXEL,
        grid.south + rows[1] * PIXEL,
    )
    return _wgs84(utm)


def _places(geometries: dict[str, BaseGeometry]) -> pl.DataFrame:
    points = [geometry.representative_point() for geometry in geometries.values()]
    return pl.DataFrame(
        {
            "polygon_id": list(geometries),
            "lat": [point.y for point in points],
            "lon": [point.x for point in points],
            "geometry": [geometry.wkb for geometry in geometries.values()],
        }
    )


def _maybe_vector(grid: Grid, geometry: BaseGeometry, **options: int) -> Vector | None:
    plan = plan_places(_places({"p": geometry}), grid.tiles)
    (places,) = plan.values()
    return place_vectors(places, **options)[0]


def _vector(grid: Grid, geometry: BaseGeometry, **options: int) -> Vector:
    vector = _maybe_vector(grid, geometry, **options)
    assert vector is not None
    return vector


def _aef(vector: Vector) -> np.ndarray:
    assert vector.aef is not None
    return vector.aef


# --- Dequantising and combining ---------------------------------------------------------------------


def test_dequantise_follows_the_documented_formula() -> None:
    values = np.array([[0, 127, -127, 64, -1] + [0] * (BANDS - 5)], dtype=np.int8)
    vectors = dequantise(values)
    assert vectors.dtype == np.float32
    expected = [0, (127 / 127.5) ** 2, -((127 / 127.5) ** 2), (64 / 127.5) ** 2, -((1 / 127.5) ** 2)]
    np.testing.assert_allclose(vectors[0, :5], expected, rtol=1e-6)


def test_nodata_masks_the_pixel_in_all_64_bands() -> None:
    values = np.full((3, BANDS), 10, dtype=np.int8)
    values[1, 5] = NODATA
    values[2] = NODATA
    vectors = dequantise(values)
    assert not np.isnan(vectors[0]).any()
    assert np.isnan(vectors[1]).all()
    assert np.isnan(vectors[2]).all()


def test_a_uniform_polygon_has_coherence_one_and_a_unit_vector() -> None:
    vectors = np.tile(np.arange(1, BANDS + 1, dtype=np.float32), (5, 1))
    aef, coherence = combine(vectors)
    assert coherence == pytest.approx(1)
    assert np.linalg.norm(aef) == pytest.approx(1)
    np.testing.assert_allclose(aef, vectors[0] / np.linalg.norm(vectors[0]), rtol=1e-6)


def test_the_unit_vectors_are_summed_then_renormalised() -> None:
    aef, coherence = combine(np.stack([2 * E0, E1, 3 * E1]))
    # Unit vectors e0, e1, e1: the sum is (1, 2), its length sqrt(5), the mean's length sqrt(5) / 3.
    np.testing.assert_allclose(aef[:2], np.array([1, 2]) / np.sqrt(5), rtol=1e-6)
    assert coherence == pytest.approx(np.sqrt(5) / 3)
    assert aef.dtype == np.float32


# --- Zones and the index ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lon", "lat", "zone"),
    [(5.99, 45, "31N"), (6.0, 45, "32N"), (-0.1, -1, "30S"), (-180, 10, "1N"), (180, 10, "60N")],
)
def test_utm_zone_of_a_point(lon: float, lat: float, zone: str) -> None:
    assert utm_zone(lon, lat) == zone


def test_tiles_are_read_over_https_or_from_a_folder() -> None:
    path = "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2021/31N/x.tiff"
    assert tile_path(SOURCE, path) == f"/vsicurl/{SOURCE}/2021/31N/x.tiff"
    assert tile_path("/data/aef", path) == "/data/aef/2021/31N/x.tiff"
    assert SOURCE.startswith("https://")


def test_the_index_keeps_the_year_and_points_at_the_source(grid: Grid) -> None:
    assert [tile.zone for tile in grid.tiles] == ["31N", "31N", "32N"]
    assert [Path(tile.path).name for tile in grid.tiles] == ["a.tiff", "b.tiff", "c.tiff"]
    assert all(Path(tile.path).is_file() for tile in grid.tiles)
    assert grid.tiles[0].footprint.bounds[2] == pytest.approx(LON)  # clipped to its zone


def test_a_local_index_is_read_in_place(grid: Grid, tmp_path: Path) -> None:
    assert fetch_index(str(grid.source), tmp_path) == grid.source / INDEX_FILE
    assert not list(tmp_path.iterdir())


def test_a_remote_index_is_downloaded_once(grid: Grid, tmp_path: Path) -> None:
    url = (grid.source).as_uri()
    target = fetch_index(url, tmp_path / "cache")
    assert target == tmp_path / "cache" / INDEX_FILE
    assert target.read_bytes() == (grid.source / INDEX_FILE).read_bytes()
    target.write_bytes(b"kept")
    assert fetch_index(url, tmp_path / "cache").read_bytes() == b"kept"


def test_places_take_their_polygon_from_the_shapes_in_order() -> None:
    places = pl.DataFrame({"polygon_id": ["b", "a"], "lat": [1.0, 2.0], "lon": [3.0, 4.0]})
    shapes = pl.DataFrame({"polygon_id": ["a", "b", "c"], "geometry": [b"A", b"B", b"C"]})
    table = with_geometry(places, shapes)
    assert table.columns == ["polygon_id", "lat", "lon", "geometry"]
    assert table["geometry"].to_list() == [b"B", b"A"]


def test_a_place_without_a_polygon_in_the_shapes_fails() -> None:
    places = pl.DataFrame({"polygon_id": ["a", "z"], "lat": [1.0, 2.0], "lon": [3.0, 4.0]})
    shapes = pl.DataFrame({"polygon_id": ["a"], "geometry": [b"A"]})
    with pytest.raises(ValueError, match="1 places have no polygon"):
        with_geometry(places, shapes)


def test_places_are_planned_by_the_zone_of_their_point(grid: Grid) -> None:
    places = _places(
        {
            "a": _utm_box(grid, (1, 6), (1, 6)),
            "c": box(LON + 0.001, LAT, LON + 0.0011, LAT + 0.0001),
            "far": box(20, 50, 20.001, 50.001),
        }
    )
    plan = plan_places(places, grid.tiles)
    assert {zone: [place.polygon_id for place in zone_places] for zone, zone_places in plan.items()} == {
        "31N": ["a"],
        "32N": ["c"],
        "34N": ["far"],
    }
    assert plan["34N"][0].tiles == ()
    assert {tile.zone for tile in plan["31N"][0].tiles} == {"31N"}


# --- One vector per place ---------------------------------------------------------------------------


def test_the_pixels_inside_one_tile_give_its_vector(grid: Grid) -> None:
    vector = _vector(grid, _utm_box(grid, (1, 6), (1, 6)))
    assert vector.method == POLYGON
    assert vector.n_pixels == 25
    assert vector.nodata_share == 0
    assert vector.coherence == pytest.approx(1)
    np.testing.assert_allclose(_aef(vector), E0, atol=1e-6)


def test_a_polygon_over_two_tiles_averages_their_pixels(grid: Grid) -> None:
    vector = _vector(grid, _utm_box(grid, (-5, 5), (10, 15)))
    assert vector.n_pixels == 50
    np.testing.assert_allclose(_aef(vector), (E0 + E1) / np.sqrt(2), atol=1e-6)
    assert vector.coherence == pytest.approx(1 / np.sqrt(2))


def test_a_polygon_over_two_blocks_reads_both(grid: Grid) -> None:
    vector = _vector(grid, _utm_box(grid, (2, 12), (10, 20)))
    assert vector.n_pixels == 100
    np.testing.assert_allclose(_aef(vector), E0, atol=1e-6)


def test_only_the_blocks_with_a_pixel_inside_are_read(grid: Grid) -> None:
    # An L over three of B's four blocks: its bounding box covers the fourth, which holds no pixel of it.
    geometry = _utm_box(grid, (-31, -2), (10, 12)).union(_utm_box(grid, (-31, -29), (10, 30)))
    vector = _vector(grid, geometry)
    assert vector.n_pixels == 29 * 2 + 2 * 18
    np.testing.assert_allclose(_aef(vector), E1, atol=1e-6)


def test_a_polygon_with_no_pixel_centre_takes_the_pixel_under_its_centroid(grid: Grid) -> None:
    utm = box(grid.west + 11, grid.south + 11, grid.west + 12, grid.south + 12)
    vector = _vector(grid, _wgs84(utm))
    assert vector.method == CENTROID
    assert vector.n_pixels == 1
    np.testing.assert_allclose(_aef(vector), E0, atol=1e-6)


def test_a_polygon_outside_every_tile_has_no_vector(grid: Grid) -> None:
    assert _maybe_vector(grid, box(20, 50, 20.001, 50.001)) is None


def test_a_centroid_outside_the_rasters_has_no_vector(grid: Grid) -> None:
    # Inside B's footprint but past the raster's southern edge: the footprint is only a filter.
    utm = box(grid.west - 300, grid.south - 30, grid.west - 299, grid.south - 29)
    tiles = [Tile(grid.tiles[1].path, "31N", box(-180, 0, 180, 90))]
    places = plan_places(_places({"p": _wgs84(utm)}), tiles)
    assert place_vectors(places["31N"])[0] is None


def test_more_pixels_than_the_cap_are_sampled_with_the_seed(grid: Grid) -> None:
    geometry = _utm_box(grid, (-5, 5), (10, 20))
    first = _vector(grid, geometry, max_pixels=10, seed=1)
    again = _vector(grid, geometry, max_pixels=10, seed=1)
    other = _vector(grid, geometry, max_pixels=10, seed=6)
    assert first.method == SAMPLED
    assert first.n_pixels == 10
    np.testing.assert_array_equal(_aef(first), _aef(again))
    assert not np.array_equal(_aef(first), _aef(other))
    assert MAX_PIXELS == 10_000


def test_a_polygon_over_two_zones_sums_both_without_counting_a_pixel_twice(grid: Grid) -> None:
    geometry = box(LON - 0.001, LAT - 0.0005, LON + 0.001, LAT + 0.0005)
    vector = _vector(grid, geometry)
    area = _project(shapely.segmentize(geometry, 1e-5), WGS84, ZONE_CRS["31N"]).area
    assert vector.n_pixels == pytest.approx(area / PIXEL**2, rel=0.05)
    west, east = _aef(vector)[0], -_aef(vector)[2]
    assert west > 0
    assert east > 0
    assert west / east == pytest.approx(1, rel=0.1)  # the meridian splits the box in two halves
    assert np.linalg.norm(_aef(vector)) == pytest.approx(1)


def test_the_nodata_share_counts_the_pixels_inside(grid: Grid) -> None:
    vector = _vector(grid, _utm_box(grid, (-30, -25), (5, 15)))
    assert vector.nodata_share == pytest.approx(0.3)
    assert vector.n_pixels == 35
    np.testing.assert_allclose(_aef(vector), E1, atol=1e-6)


def test_a_polygon_all_nodata_has_no_vector_and_a_nodata_share_of_one(grid: Grid) -> None:
    vector = _vector(grid, _utm_box(grid, (-30, -25), (0, 5)))
    assert vector.aef is None
    assert vector.n_pixels == 0
    assert vector.nodata_share == 1


def test_vectors_are_the_same_over_two_processes(grid: Grid) -> None:
    places = plan_places(
        _places({"a": _utm_box(grid, (1, 6), (1, 6)), "ab": _utm_box(grid, (-5, 5), (10, 15))}), grid.tiles
    )["31N"]
    one = place_vectors(places, workers=1)
    two = place_vectors(places, workers=2)
    assert [vector and vector.n_pixels for vector in one] == [vector and vector.n_pixels for vector in two]


def test_the_tiles_are_read_with_the_band_blocks_fetched_in_parallel(
    grid: Grid, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each window pulls 64 band blocks: GDAL must fetch them at once, over HTTP/2, not one by one (#136)."""
    seen: list[dict[str, object]] = []
    real_open = rasterio.open

    def spy(path: str) -> object:
        seen.append(rasterio.env.getenv())
        return real_open(path)

    monkeypatch.setattr(rasterio, "open", spy)
    _vector(grid, _utm_box(grid, (1, 6), (1, 6)))
    assert seen
    for options in seen:
        assert options["GDAL_NUM_THREADS"] == "ALL_CPUS"
        assert options["GDAL_HTTP_MULTIPLEX"] == "YES"
        assert options["GDAL_HTTP_VERSION"] == "2"


# --- Zones, parts and the command -------------------------------------------------------------------


def _zone_places(grid: Grid) -> pl.DataFrame:
    return _places(
        {
            "a": _utm_box(grid, (1, 6), (1, 6)),
            "ab": _utm_box(grid, (-5, 5), (10, 15)),
            "nodata": _utm_box(grid, (-30, -25), (0, 10)),
            "far": box(20, 50, 20.001, 50.001),
            "c": box(LON + 0.0005, LAT, LON + 0.001, LAT + 0.0005),
        }
    )


def test_each_zone_writes_one_part_of_the_kept_places(grid: Grid, tmp_path: Path) -> None:
    logged: list[Mapping[str, float]] = []
    counts = sample_zones(plan_places(_zone_places(grid), grid.tiles), tmp_path, log=logged.append)
    assert sorted(path.name for path in tmp_path.glob("*.parquet")) == [
        part_file("31N"),
        part_file("32N"),
        part_file("34N"),
    ]
    part = pl.read_parquet(tmp_path / part_file("31N"))
    assert part.columns == list(COLUMNS)
    assert part["polygon_id"].to_list() == ["a", "ab"]
    assert part.schema["aef"] == pl.Array(pl.Float32, BANDS)
    assert part["method"].to_list() == [POLYGON, POLYGON]
    assert counts["31N"] == dict(zip(COUNTS, [3, 2, 0, 0, 1, 0], strict=True))
    np.testing.assert_allclose(
        pl.read_parquet(tmp_path / part_file("32N"))["aef"][0].to_numpy(), -E2, atol=1e-6
    )
    assert counts["34N"]["no_pixel"] == 1
    assert pl.read_parquet(tmp_path / part_file("34N")).height == 0
    assert json.loads((tmp_path / "part-31N.json").read_text(encoding="utf-8")) == counts["31N"]
    assert [set(metrics) for metrics in logged] == [
        {"places_done", "places_per_s", "centroid_share", "nodata_share"}
    ] * 3
    assert [metrics["places_done"] for metrics in logged] == [3, 4, 5]


def test_a_place_over_the_nodata_limit_is_dropped_and_counted(grid: Grid, tmp_path: Path) -> None:
    counts = sample_zones(plan_places(_zone_places(grid), grid.tiles), tmp_path)
    assert counts["31N"]["too_much_nodata"] == 1
    assert "nodata" not in pl.read_parquet(tmp_path / part_file("31N"))["polygon_id"].to_list()


def test_a_finished_zone_is_not_read_again(grid: Grid, tmp_path: Path) -> None:
    plan = plan_places(_zone_places(grid), grid.tiles)
    sample_zones(plan, tmp_path)
    before = (tmp_path / part_file("31N")).read_bytes()
    missing = [Tile(str(tmp_path / "missing.tiff"), tile.zone, tile.footprint) for tile in grid.tiles]
    counts = sample_zones(plan_places(_zone_places(grid), missing), tmp_path)
    assert counts == {}
    assert (tmp_path / part_file("31N")).read_bytes() == before


def test_aef_sample_writes_the_parts_of_the_places(
    grid: Grid,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    places = _zone_places(grid)
    corpus = tmp_path / "corpus"
    (corpus / Path(SHAPES).parent).mkdir(parents=True)
    places.select("polygon_id", "geometry").write_parquet(corpus / Path(SHAPES).parent / "train-0.parquet")
    asked: dict[str, object] = {}

    def snapshot(repo: str, patterns: list[str], *, revision: str | None = None) -> Path:
        asked.update(repo=repo, patterns=patterns, revision=revision)
        return corpus

    monkeypatch.setattr(hub, "snapshot", snapshot)
    monkeypatch.delenv("GEORESET_TRACKIO", raising=False)
    root = tmp_path / "root"
    root.mkdir()
    places.drop("geometry").write_parquet(root / PLACES_FILE)
    (root / SELECTION_FILE).write_text(json.dumps({"revision": "abc"}), encoding="utf-8")

    alphaearth_cli._aef_sample(root, source=str(grid.source), workers=1)

    assert asked == {"repo": settings.SOURCE_DATASET, "patterns": [SHAPES], "revision": "abc"}
    assert pl.read_parquet(root / FOLDER / part_file("31N"))["polygon_id"].to_list() == ["a", "ab"]
    lines = [re.sub(f"^{TIME} ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == "5 places in 3 zones, 3 tiles of 2021"
    assert lines[1].startswith("31N: 2 of 3 kept")
    assert lines[-1] == "kept 3 of 5: too_much_nodata 1, no_pixel 1"
