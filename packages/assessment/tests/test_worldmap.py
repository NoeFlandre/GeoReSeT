from pathlib import Path

import h3
import polars as pl

from georeset_corpus_assessment.geometry import outline, polygon_rings
from georeset_corpus_assessment.worldmap import draw, draw_polygons, draw_split


def test_the_units_map_counts_the_units_of_each_cell_and_frames_them(tmp_path: Path, monkeypatch) -> None:
    from georeset_common import worldmap as style

    drawn = []
    monkeypatch.setattr(style, "counts_map", lambda *a, **k: drawn.append((a, k)) or a[2])
    cell = "851fb467fffffff"
    rows = pl.DataFrame({"cell": [cell, cell, "851fb46ffffffff"]})
    draw(rows, tmp_path / "units.png", "photo")
    ((cells, counts, _, label), kwargs) = drawn[0]
    assert cells.tolist() == [h3.str_to_int(cell), h3.str_to_int("851fb46ffffffff")]
    assert counts.tolist() == [2, 1]
    assert label == "Photos per H3 cell (resolution 5), 3 photos. Light grey: land with no photo."
    west, east, south, north = kwargs["extent"]
    assert west < 2.4 < east
    assert south < 48.9 < north


def test_draw_split_shows_train_and_test_regions(tmp_path: Path) -> None:
    paris = h3.cell_to_parent(h3.latlng_to_cell(48.85, 2.35, 5), 2)
    fiji = h3.cell_to_parent(h3.latlng_to_cell(-17.0, 179.9, 5), 2)  # across the antimeridian
    target = draw_split([paris], [fiji], tmp_path / "split.png")
    assert target.read_bytes()[:4] == b"\x89PNG"


def test_polygon_rings_split_multipolygons() -> None:
    from shapely.geometry import MultiPolygon, box

    rings = polygon_rings([box(0, 0, 1, 1), MultiPolygon([box(2, 2, 3, 3), box(4, 4, 5, 5)])])
    assert len(rings) == 3
    assert rings[0][0] == (1.0, 0.0)


def test_draw_polygons_writes_a_map(tmp_path: Path) -> None:
    from shapely.geometry import box

    target = draw_polygons([box(2.3, 48.8, 2.4, 48.9)], tmp_path / "places.png")
    assert target.read_bytes()[:4] == b"\x89PNG"


def test_an_outline_is_the_hexagon_of_a_cell_in_lon_lat() -> None:
    ring = outline(h3.latlng_to_cell(48.85, 2.35, 5))
    assert len(ring) == 6
    assert all(2 < lon < 3 and 48 < lat < 49 for lon, lat in ring)
