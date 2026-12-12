"""Each photo pool's own section: its scores by landscape score."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import markdown_table
from georeset_corpus_assessment.comparison.by_source import SMALL_SLICE, gold_mix, slice_cells
from georeset_corpus_assessment.knn import CARD_K
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    SCORE_MODEL,
)

if TYPE_CHECKING:
    from georeset_corpus_assessment.comparison.pools import Variant
    from georeset_corpus_assessment.landscape import Landscape


# The landscape-score thirds, lowest scores first.
THIRDS = ("bottom", "middle", "top")


def _thirds(tables: Landscape) -> pl.DataFrame:
    return tables.scores.filter(pl.col("binning") == "tercile", pl.col("level") == 1)


def pool_landscape_section(pool: Variant, tables: Landscape) -> str:
    """Return a photo pool's own section: its scores and class mix per third."""
    return f"""## Landscape score

Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}), as published with the [photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}): high for open views of the land, low for close-ups, people, text and maps; the [photos dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}#how-it-was-built) shows example photos at each score. The sample is ranked by that score and cut into thirds of equal size, each scored on its own (micro and macro F1 at level 1, 95% intervals). The thirds are not reweighted to one class mix: `Gold classes` gives each third's most frequent classes, so a gap between thirds can come from easier classes as well as from better captions. Nearest neighbours are at k = {CARD_K}, on their own test photos. Every level, k and tenth, and a baseline that answers each part's most frequent class, are in `{LANDSCAPE_SCORES}`; every class of every part is in `{LANDSCAPE_GOLD}`, with the model's F1 on it in `{LANDSCAPE_CLASSES}`.

{_third_table(pool, tables)}

*Table: one row per third of the sample, from the lowest landscape scores to the highest; F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets; † and italics mark a third of fewer than {SMALL_SLICE} photos.*

"""


def _third_table(pool: Variant, tables: Landscape) -> str:
    gold = tables.gold.filter(
        pl.col("binning") == "tercile",
        pl.col("sample") == "model",
        pl.col("level") == 1,
    )
    thirds = _thirds(tables)
    knn = (
        thirds.filter(pl.col("method") == "knn", pl.col("k") == CARD_K)
        if pool.knn is not None
        else thirds.clear()
    )
    rows = [
        [
            THIRDS[row["bin"] - 1],
            f"{row['score_low']:.1e} to {row['score_high']:.1e}",
            *slice_cells(row),
            gold_mix(gold.filter(pl.col("bin") == row["bin"])),
            *slice_cells(next(iter(knn.filter(pl.col("bin") == row["bin"]).to_dicts()), None)),
        ]
        for row in thirds.filter(pl.col("method") == "model").to_dicts()
    ]
    return markdown_table(
        [
            "Third",
            "Landscape scores",
            "Photos",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour photos",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )
