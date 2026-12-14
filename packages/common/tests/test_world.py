import h3.api.basic_int as h3_int
import numpy as np

from georeset_common import world

PARIS = h3_int.latlng_to_cell(48.85, 2.35, 4)
FIJI = h3_int.latlng_to_cell(-17.0, 180.0, 4)  # a cell across the antimeridian


def test_land_rings_read_the_outer_ring_of_polygons_and_multipolygons() -> None:
    square = [[0, 0], [1, 0], [1, 1], [0, 0]]
    geojson = {
        "features": [
            {"geometry": {"type": "Polygon", "coordinates": [square, square]}},
            {"geometry": {"type": "MultiPolygon", "coordinates": [[square], [square]]}},
        ]
    }
    rings = world.land_rings(geojson)
    assert len(rings) == 3
    assert rings[0] == [(0, 0), (1, 0), (1, 1), (0, 0)]


def test_the_packaged_land_is_natural_earth_110m() -> None:
    land = world.land()
    assert len(land["features"]) == 127
    assert world.land() is land  # read once
    assert len(world.land_rings()) > 100


def test_equal_earth_matches_the_published_extents() -> None:
    x, y = world.equal_earth(np.array([0.0, 180.0, -90.0, 0.0]), np.array([0.0, 0.0, 30.0, 90.0]))
    # On a unit sphere: 2.7066 at the equator's ends, 1.3174 at the pole.
    np.testing.assert_allclose(x[[0, 1, 3]], [0.0, 2.70663, 0.0], atol=1e-4)
    np.testing.assert_allclose(y[[0, 1, 3]], [0.0, 0.0, 1.31736], atol=1e-4)
    assert x[2] < 0 < y[2] < y[3]
    assert np.isclose(world.equal_earth(np.array([90.0]), np.zeros(1))[0][0], x[1] / 2)


def test_cell_rings_draw_one_ring_per_cell_and_two_across_the_antimeridian() -> None:
    rings, owners = world.cell_rings(np.array([PARIS, FIJI], np.uint64))
    assert owners.tolist() == [0, 1, 1]
    assert owners.dtype == np.int64
    assert all(ring.shape == (6, 2) for ring in rings)
    # The two copies of the cell across ±180° lie on either side of the map.
    assert rings[1][:, 0].mean() < 0 < rings[2][:, 0].mean()


def test_the_maps_span_from_south_of_patagonia_to_north_of_greenland() -> None:
    assert world.LATITUDES == (-60, 85)


def test_the_maps_and_the_explorers_each_have_one_h3_resolution() -> None:
    assert world.MAP_RESOLUTION == 5  # cells of about 250 km², every card map
    assert world.EXPLORER_RESOLUTION == 4  # cells of about 1,770 km², where the explorers open
    assert world.EXPLORER_RESOLUTION in world.EXPLORER_RESOLUTIONS
    assert list(world.EXPLORER_RESOLUTIONS) == sorted(set(world.EXPLORER_RESOLUTIONS))


def test_outline_is_the_closed_edge_of_the_world() -> None:
    ring = world.outline(146)  # one point per degree, the equator included
    assert ring.shape == (292, 2)
    np.testing.assert_allclose(ring[:, 0].max(), 2.70663, atol=1e-4)
    np.testing.assert_allclose(ring[:146, 0], -ring[146:, 0][::-1])


def test_outline_stops_at_the_maps_latitudes() -> None:
    """Cells beyond the map's range (Antarctica) are clipped, not drawn over the colour bar."""
    _, (south, north) = world.equal_earth(np.zeros(2), np.array(world.LATITUDES))
    ring = world.outline(5)
    np.testing.assert_allclose([ring[:, 1].min(), ring[:, 1].max()], [south, north])


def test_land_cells_are_the_cells_on_land_within_the_maps_latitudes() -> None:
    land = world.land_cells(3)
    assert h3_int.latlng_to_cell(48.85, 2.35, 3) in land
    assert h3_int.latlng_to_cell(-10.0, -140.0, 3) not in land  # the Pacific
    assert h3_int.latlng_to_cell(-80.0, 0.0, 3) not in land  # Antarctica is south of the maps
    assert land.dtype == np.uint64
    assert np.all(np.diff(land.astype(np.int64)) > 0)
    assert world.land_cells(3) is land  # computed once


def test_a_ring_across_the_antimeridian_is_projected_on_both_sides() -> None:
    lon, lat = np.array([179.5, -179.5, -179.5, 179.5]), np.array([10.0, 10.0, 11.0, 11.0])
    sides = world.projected(lon, lat)
    assert len(sides) == 2
    assert all(np.ptp(side[:, 0]) < 0.1 for side in sides)
    assert sides[0][:, 0].max() < 0 < sides[1][:, 0].min()


def test_a_ring_elsewhere_is_projected_once() -> None:
    (ring,) = world.projected(np.array([10.0, 11.0, 11.0]), np.array([10.0, 10.0, 11.0]))
    np.testing.assert_allclose(
        ring, np.column_stack(world.equal_earth(np.array([10.0, 11.0, 11.0]), np.array([10.0, 10.0, 11.0])))
    )
