"""The root card's result charts: what each draws, and that both come out as PNG images."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.comparison.figures import (
    SIGNAL_FIGURE,
    TEXTS_FIGURE,
    card_figures,
    landuse_rows,
    translated_rows,
)
from test_comparison import make_variant

if TYPE_CHECKING:
    from georeset_corpus_assessment.comparison import Variant
    from georeset_corpus_assessment.legend import Legend

PNG = b"\x89PNG"
LABELS = "EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels"


def scored(pool: Variant, micro: float) -> Variant:
    """Return ``pool`` with every micro F1 (and its interval) set to ``micro``."""
    return replace(
        pool,
        metrics=pool.metrics.with_columns(
            micro_f1=pl.lit(micro), micro_f1_low=pl.lit(micro), micro_f1_high=pl.lit(micro)
        ),
    )


def test_the_land_use_chart_pairs_the_no_and_yes_pools_of_each_labeller(legend: Legend) -> None:
    yes, no = scored(make_variant(legend, "yes", 10), 0.6), scored(make_variant(legend, "no", 20), 0.4)

    rows, series = landuse_rows([yes, no])

    assert rows == [
        ("EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels", [(0.4, 0.4, 0.4), (0.6, 0.6, 0.6)])
    ]
    assert [name for name, _, _ in series] == ["Does not describe land use", "Describes land use"]


def test_the_translation_chart_pairs_each_run_with_its_english_cells(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    translated = replace(scored(yes, 0.3), sentences="translated", folder="t/")
    matched = replace(scored(yes, 0.5), sentences="matched", folder="m/")

    rows, _ = translated_rows([yes, translated, matched])

    assert rows == [
        ("EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels", [(0.5, 0.5, 0.5), (0.3, 0.3, 0.3)])
    ]
    assert translated_rows([yes, translated]) == ([], translated_rows([])[1])


def test_both_charts_come_out_as_png_images(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    pools = [
        yes,
        make_variant(legend, "no", 20),
        replace(yes, sentences="translated", folder="t/"),
        replace(yes, sentences="matched", folder="m/"),
    ]

    figures = card_figures(pools)

    assert list(figures) == [SIGNAL_FIGURE, TEXTS_FIGURE]
    assert all(image.startswith(PNG) for image in figures.values())
