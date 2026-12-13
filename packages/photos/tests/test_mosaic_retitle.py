import pytest
from PIL import Image

from georeset_photos import landscape_mosaic as mosaic
from georeset_photos import mosaic_retitle as retitle


def _old_mosaic(colors: list[list[tuple[int, int, int]]]) -> Image.Image:
    """A mosaic in the v4.1 layout: a 44 px title, 230 px of labels, one colour per tile."""
    width = retitle.OLD_LABEL_WIDTH + mosaic.SAMPLE * (mosaic.TILE + mosaic.GAP)
    height = retitle.OLD_TITLE_HEIGHT + len(colors) * (mosaic.TILE + mosaic.GAP)
    image = Image.new("RGB", (width, height), "white")
    for r, row in enumerate(colors):
        for c, color in enumerate(row):
            left = retitle.OLD_LABEL_WIDTH + c * (mosaic.TILE + mosaic.GAP)
            top = retitle.OLD_TITLE_HEIGHT + r * (mosaic.TILE + mosaic.GAP)
            image.paste(Image.new("RGB", (mosaic.TILE, mosaic.TILE), color), (left, top))
    return image


def _colors(rows: int) -> list[list[tuple[int, int, int]]]:
    return [[(20 * r, 30 * c, 100) for c in range(mosaic.SAMPLE)] for r in range(rows)]


def test_tiles_are_the_squares_of_the_old_grid_row_by_row():
    colors = _colors(2)
    rows = retitle.tiles(_old_mosaic(colors))
    assert [[t.getpixel((120, 120)) for t in row] for row in rows] == colors
    assert all(t.size == (mosaic.TILE, mosaic.TILE) for row in rows for t in row)


def test_retitled_keeps_every_photo_in_its_place_under_the_new_header():
    thresholds = (0.3, 0.4, 0.5)
    colors = _colors(len(mosaic.score_bands(thresholds)))
    image = retitle.retitled(_old_mosaic(colors), "flickr", thresholds)
    assert image.size == mosaic.draw("Flickr", [("", [])] * len(colors)).size
    for r, row in enumerate(colors):
        for c, color in enumerate(row):
            left = mosaic.LABEL_WIDTH + c * (mosaic.TILE + mosaic.GAP)
            top = mosaic.HEADER_HEIGHT + r * (mosaic.TILE + mosaic.GAP)
            assert image.getpixel((left + 120, top + 120)) == color


def test_retitled_refuses_a_mosaic_with_another_number_of_bands():
    with pytest.raises(ValueError, match="rows"):
        retitle.retitled(_old_mosaic(_colors(2)), "flickr", (0.3, 0.4, 0.5))
