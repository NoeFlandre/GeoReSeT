"""Open-licensed example photos of each landscape-score tenth."""

import io
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from PIL import Image

from georeset_corpus_assessment.landscape_examples import (
    examples_figure,
    is_open,
    pick_examples,
    render_examples,
    tenth_ranges,
)
from georeset_corpus_assessment.legend import Legend
from support import photo_pool

RANGES = pl.DataFrame({"bin": [1, 2], "score_low": [0.0, 0.5], "score_high": [0.4, 0.9]})


def photos() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "mapillary", "flickr", "wikimedia"],
            "photo_id": ["1", "2", "3", "4", "5"],
            "score": [0.1, 0.2, 0.6, 0.45, 0.7],
            "license": [
                "CC BY 2.0",
                "All Rights Reserved",
                "CC BY-SA 4.0",
                "CC BY 2.0",
                "CC BY SA 3.0",
            ],
        }
    )


def jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (40, 20), "green").save(out, format="JPEG")
    return out.getvalue()


def test_only_licences_that_allow_reuse_with_credit_are_open() -> None:
    assert [
        is_open(licence)
        for licence in (
            "CC BY 2.0",
            "CC BY-SA 4.0",
            "CC0 1.0",
            "Public Domain Mark 1.0",
            "CC BY-NC 2.0",
            "CC BY-ND 4.0",
            "All Rights Reserved",
            None,
        )
    ] == [True, True, True, True, False, False, False, False]


def test_examples_are_open_photos_with_a_source_page_inside_a_tenths_range() -> None:
    picks = pick_examples(photos(), RANGES, per_tenth=3)

    # 2 is not open, 4 falls between the two ranges, 5 has no source page.
    assert picks.select("bin", "id").rows() == [(1, "flickr/1"), (2, "mapillary/3")]
    assert picks["page"].to_list() == [
        "https://www.flickr.com/photo.gne?id=1",
        "https://www.mapillary.com/app/?pKey=3",
    ]


def test_each_tenth_keeps_at_most_its_share_in_a_stable_order() -> None:
    many = pl.DataFrame(
        {
            "platform": ["flickr"] * 6,
            "photo_id": [str(index) for index in range(6)],
            "score": [0.1] * 6,
            "license": ["CC BY 2.0"] * 6,
        }
    )

    first = pick_examples(many, RANGES, per_tenth=2)

    assert first.height == 2
    assert first.equals(pick_examples(many.reverse(), RANGES, per_tenth=2))


def test_the_grid_has_a_column_per_tenth_and_a_row_per_example() -> None:
    picks = pick_examples(photos(), RANGES, per_tenth=2)
    images = dict.fromkeys(picks["id"], jpeg())

    panels = examples_figure(picks, images, tenths=2, per_tenth=2).get_axes()

    assert len(panels) == 4
    assert [axes.get_title() for axes in panels[:2]] == ["1 (lowest)", "2 (highest)"]
    assert [bool(axes.get_images()) for axes in panels] == [True, True, False, False]


def test_the_grid_and_its_credits_are_written(tmp_path: Path) -> None:
    picks = pick_examples(photos(), RANGES, per_tenth=1)

    paths = render_examples(picks, dict.fromkeys(picks["id"], jpeg()), tmp_path, tenths=2, per_tenth=1)

    assert paths == [
        tmp_path / "assets" / "landscape_examples.jpg",
        tmp_path / "assets" / "landscape_examples.csv",
    ]
    assert paths[0].read_bytes().startswith(b"\xff\xd8")
    assert pl.read_csv(paths[1]).columns == ["tenth", "id", "score", "license", "page"]


def test_a_pools_tenths_give_their_score_ranges(legend: Legend) -> None:
    pool = photo_pool(legend, "eunis", [0.9, 0.5, 0.1])

    assert tenth_ranges(pool).rows() == [(1, 0.1, 0.1), (4, 0.5, 0.5), (7, 0.9, 0.9)]
    with pytest.raises(ValueError, match="has no landscape tables"):
        tenth_ranges(replace(pool, landscape=None))
