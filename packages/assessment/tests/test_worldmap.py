from pathlib import Path

import h3
import polars as pl

from georeset_corpus_assessment.geometry import (
    antimeridian_copies,
    bounds,
    copies,
    count_limits,
    frame,
    hexagons,
    outline,
    polygon_rings,
)
from georeset_corpus_assessment.worldmap import draw, draw_polygons, draw_split

LAND = [[(0.0, 40.0), (15.0, 40.0), (15.0, 50.0), (0.0, 40.0)]]


def test_bounds_add_a_margin_and_stay_on_the_globe() -> None:
    assert bounds([-179.0, 10.0], [40.0, 89.0]) == (-180.0, 13.0, 37.0, 90.0)


def test_hexagons_count_sentences_per_cell() -> None:
    cell = "851fb467fffffff"
    rows = pl.DataFrame({"cell": [cell, cell, "851fb46ffffffff"]})
    outlines, counts = hexagons(rows)
    assert counts == [2, 1]
    assert len(outlines[0]) == 6


def test_draw_split_shows_train_and_test_regions(tmp_path: Path) -> None:
    paris = h3.cell_to_parent(h3.latlng_to_cell(48.85, 2.35, 5), 2)
    rome = h3.cell_to_parent(h3.latlng_to_cell(41.9, 12.5, 5), 2)
    target = draw_split([paris], [rome], LAND, tmp_path / "split.png")
    assert target.stat().st_size > 0


def test_polygon_rings_split_multipolygons() -> None:
    from shapely.geometry import MultiPolygon, box

    rings = polygon_rings([box(0, 0, 1, 1), MultiPolygon([box(2, 2, 3, 3), box(4, 4, 5, 5)])])
    assert len(rings) == 3
    assert rings[0][0] == (1.0, 0.0)


def test_draw_polygons_writes_a_map(tmp_path: Path) -> None:
    from shapely.geometry import box

    target = draw_polygons([box(2.3, 48.8, 2.4, 48.9)], LAND, tmp_path / "places.png")
    assert target.stat().st_size > 0


def _span(ring: list[tuple[float, float]]) -> float:
    lons = [lon for lon, _ in ring]
    return max(lons) - min(lons)


def test_a_cell_across_the_antimeridian_becomes_two_narrow_copies() -> None:
    # Drawn as given, this Fiji cell spans the whole globe as a horizontal band.
    ring = outline(h3.latlng_to_cell(0.0, 179.9, 2))
    assert _span(ring) > 300
    copies = antimeridian_copies(ring)
    assert len(copies) == 2
    assert all(_span(copy) < 5 for copy in copies)
    east, west = sorted(copies, key=lambda copy: copy[0][0], reverse=True)
    assert max(lon for lon, _ in east) > 180
    assert min(lon for lon, _ in west) < -180


def test_a_ring_away_from_the_antimeridian_is_kept() -> None:
    ring = outline(h3.latlng_to_cell(48.85, 2.35, 5))
    assert antimeridian_copies(ring) == [ring]


def test_a_ring_around_a_pole_is_kept() -> None:
    ring = [(-180.0, 80.0), (-60.0, 80.0), (60.0, 80.0), (180.0, 80.0)]
    assert antimeridian_copies(ring) == [ring]


def test_frame_gives_every_map_the_shape_of_the_world() -> None:
    west, east, south, north = frame((0.0, 10.0, 40.0, 50.0))
    assert east - west == 2 * (north - south)
    assert (west, east) == (-5.0, 15.0)
    assert frame((-180.0, 180.0, -60.0, 90.0)) == (-180.0, 180.0, -90.0, 90.0)
    assert frame((175.0, 180.0, 80.0, 90.0)) == (160.0, 180.0, 80.0, 90.0)


def test_every_map_has_the_same_size(tmp_path: Path) -> None:
    from matplotlib.image import imread
    from shapely.geometry import box

    paris = h3.latlng_to_cell(48.85, 2.35, 5)
    rows = pl.DataFrame({"cell": [paris], "lon": [2.35], "lat": [48.85]})
    fiji = h3.cell_to_parent(h3.latlng_to_cell(-17.0, 179.9, 5), 2)
    targets = [
        draw(rows, LAND, tmp_path / "units.png"),
        draw_split([fiji], [h3.cell_to_parent(paris, 2)], LAND, tmp_path / "s.png"),
        draw_polygons([box(-20.0, 0.0, 60.0, 70.0)], LAND, tmp_path / "places.png"),
    ]
    shapes = {imread(target).shape for target in targets}
    assert len(shapes) == 1


def test_count_limits_start_at_one_even_when_every_cell_holds_one() -> None:
    assert count_limits([1, 1, 1]) == (1, 2)
    assert count_limits([1, 3, 8]) == (1, 8)


def test_copies_keep_each_rings_value_on_both_sides_of_the_antimeridian() -> None:
    fiji = [(179.0, -17.0), (-179.0, -17.0), (-179.0, -18.0), (179.0, -18.0)]
    inland = [(10.0, 45.0), (11.0, 45.0), (11.0, 46.0)]
    pairs = copies([fiji, inland], [3.0, 5.0])
    assert [value for _, value in pairs] == [3.0, 3.0, 5.0]
    assert pairs[2][0] == inland


def test_bounds_stay_on_the_globe_on_every_side() -> None:
    assert bounds([-10.0, 179.0], [-89.0, 10.0]) == (-13.0, 180.0, -90.0, 13.0)


def test_rings_that_reach_the_antimeridian_without_crossing_it_are_kept() -> None:
    for ring in (
        [(-180.0, 0.0), (-170.0, 0.0), (-170.0, 10.0)],
        [(170.0, 0.0), (180.0, 0.0), (180.0, 10.0)],
        [(10.0, 0.0), (10.0, 5.0), (10.0, 10.0)],
    ):
        assert antimeridian_copies(ring) == [ring]


def test_a_ring_across_the_antimeridian_is_unwrapped_from_its_first_point() -> None:
    ring = [(179.0, 0.0), (-179.0, 0.0), (-179.0, 1.0)]

    assert antimeridian_copies(ring) == [
        [(179.0, 0.0), (181.0, 0.0), (181.0, 1.0)],
        [(-181.0, 0.0), (-179.0, 0.0), (-179.0, 1.0)],
    ]
