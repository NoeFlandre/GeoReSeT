"""EUNIS labels from the raster: polygons (shares, centroid fallback) and points."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from georeset_corpus_assessment.labelling import (
    NODATA,
    WGS84,
    centroid_label,
    label_polygon,
    point_codes,
    polygon_shares,
)
from support import RASTER_CRS, write_raster


@pytest.fixture
def raster_path(tmp_path: Path) -> Path:
    """A 10 by 10 raster, 1 unit pixels, origin at (0, 10): codes 1 left, 2 right."""
    data = np.full((10, 10), 2, dtype=np.uint16)
    data[:, :5] = 1
    data[0, 0] = NODATA
    return write_raster(tmp_path / "eunis.tif", data)


def test_polygon_over_one_class_has_that_class_alone(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        label = polygon_shares(box(0.5, 0.5, 4.5, 9.5), src)
    assert label.method == "polygon"
    assert label.codes == (1,)
    assert label.shares == (1.0,)


def test_polygon_over_two_classes_shares_and_dominant(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        label = polygon_shares(box(0.5, 0.5, 8.5, 9.5), src)
    assert label.codes == (1, 2)
    assert sum(label.shares) == pytest.approx(1.0)
    assert label.shares == pytest.approx((0.5, 0.5))


def test_polygon_with_no_pixel_centre_falls_back_to_its_centroid(
    raster_path: Path,
) -> None:
    import rasterio  # noqa: PLC0415

    tiny = box(7.1, 7.1, 7.2, 7.2)
    with rasterio.open(raster_path) as src:
        label = label_polygon(tiny, src)
    assert label.method == "centroid"
    assert label.codes == (2,)
    assert label.shares == (1.0,)


def test_polygon_on_nodata_only_is_all_nodata(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415

    nodata_pixel = box(0.1, 9.1, 0.9, 9.9)
    with rasterio.open(raster_path) as src:
        label = label_polygon(nodata_pixel, src)
    assert label.reason == "all_nodata"
    assert label.method is None


def test_polygon_outside_the_raster_has_no_label(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        label = label_polygon(box(20, 20, 21, 21), src)
    assert label.reason == "bounding_box_no_overlap"


def test_centroid_outside_the_raster_is_reported(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415
    from shapely.geometry import Point  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        label = centroid_label(Point(-1, 5), src)
    assert label.reason == "centroid_outside_raster"


def test_centroid_on_nodata_is_reported(raster_path: Path) -> None:
    import rasterio  # noqa: PLC0415
    from shapely.geometry import Point  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        label = centroid_label(Point(0.5, 9.5), src)
    assert label.reason == "nodata"


def test_point_codes_read_the_pixel_under_each_point(raster_path: Path) -> None:
    from pyproj import Transformer  # noqa: PLC0415

    back = Transformer.from_crs(RASTER_CRS, WGS84, always_xy=True).transform
    left_lon, left_lat = back(2.5, 5.5)  # pixel column 2, row 4: code 1
    right_lon, right_lat = back(7.5, 5.5)  # column 7: code 2
    nodata_lon, nodata_lat = back(0.5, 9.5)  # top-left pixel: nodata
    outside_lon, outside_lat = back(50.0, 50.0)
    codes = point_codes(
        [left_lon, right_lon, nodata_lon, outside_lon],
        [left_lat, right_lat, nodata_lat, outside_lat],
        raster_path,
    )
    assert codes == [1, 2, None, None]


def test_point_codes_with_no_points_inside_returns_nones(raster_path: Path) -> None:
    assert point_codes([0.0], [0.0], raster_path) == [None]
