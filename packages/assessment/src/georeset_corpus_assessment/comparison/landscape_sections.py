"""The photo evals' scores by landscape score: the root card's section and each photo pool's own."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    EVALS,
    markdown_table,
)
from georeset_corpus_assessment.comparison.by_source import SMALL_SLICE, gold_mix, slice_cells
from georeset_corpus_assessment.comparison.pools import Variant, best_k
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    SCORE_MODEL,
    tenth_change,
)

if TYPE_CHECKING:
    from georeset_corpus_assessment.landscape import Landscape


# The landscape-score thirds, lowest scores first.
THIRDS = ("bottom", "middle", "top")


type LandscapeEval = tuple[str, list[tuple[Variant, Landscape]]]


def landscape_evals(pools: list[Variant]) -> list[LandscapeEval]:
    """Return each photo eval that has landscape tables, with its pools, in card order."""
    by_eval: dict[tuple[str, str], list[tuple[Variant, Landscape]]] = {}
    for pool in pools:
        if pool.landscape is not None:
            by_eval.setdefault((pool.task, pool.unit), []).append((pool, pool.landscape))
    return [(heading, by_eval[task, unit]) for task, unit, heading in EVALS if (task, unit) in by_eval]


def short_heading(heading: str) -> str:
    """Return an eval heading's map, as ``EUNIS habitats``."""
    return heading.split(",", maxsplit=1)[0]


def landscape_takeaway(evals: list[LandscapeEval]) -> str:
    """Say how micro F1 moves from the bottom tenth of the landscape score to the top one, per eval."""
    lead = landscape_lead([_mean_change(members) for _, members in evals])
    return (
        f"**{lead}**: from the lowest tenth of the landscape score to the highest, micro F1 changes by "
        f"{eval_changes(evals)}. The class mix shifts across tenths too, so part of each change comes from the classes."
    )


def landscape_lead(changes: list[float]) -> str:
    """Return the lead of the landscape takeaway: up in every eval, down in every eval, or mixed."""
    if all(change > 0 for change in changes):
        return "Photos that show more of the land are read better"
    if all(change < 0 for change in changes):
        return "Photos that show more of the land are not read better"
    return "Showing more of the land does not help everywhere"


def eval_changes(evals: list[LandscapeEval]) -> str:
    """Say each eval's mean micro F1 change from the bottom tenth to the top one."""
    return " and ".join(
        f"{_mean_change(members):+.2f} on {short_heading(heading)}" for heading, members in evals
    )


def _mean_change(members: list[tuple[Variant, Landscape]]) -> float:
    return sum(tenth_change(tables) for _, tables in members) / len(members)


def _thirds(tables: Landscape) -> pl.DataFrame:
    return tables.scores.filter(pl.col("binning") == "tercile", pl.col("level") == 1)


def pool_landscape_section(pool: Variant, tables: Landscape) -> str:
    """Return a photo pool's own section: its scores and class mix per third."""
    return f"""## Landscape score

Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}), as published with the [photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}): high for open views of the land, low for close-ups, people, text and maps; the [photos dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}#how-it-was-built) shows example photos at each score. The sample is ranked by that score and cut into thirds of equal size, each scored on its own (micro and macro F1 at level 1, 95% intervals). The thirds are not reweighted to one class mix: `Gold classes` gives each third's most frequent classes, so a gap between thirds can come from easier classes as well as from better captions. Nearest neighbours are at the k with the best micro F1, on their own test photos. Every level, k and tenth, and a baseline that answers each part's most frequent class, are in `{LANDSCAPE_SCORES}`; every class of every part is in `{LANDSCAPE_GOLD}`, with the model's F1 on it in `{LANDSCAPE_CLASSES}`.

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
        thirds.filter(pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics))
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
