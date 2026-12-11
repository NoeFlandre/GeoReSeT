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
    EXAMPLES_CREDITS,
    EXAMPLES_FIGURE,
    LANDSCAPE_CLASSES,
    LANDSCAPE_CLASSES_FIGURE,
    LANDSCAPE_DIR,
    LANDSCAPE_FIGURE,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    SCORE_MODEL,
    class_f1,
    class_name,
    frequent_classes,
    shrinking_class,
    tenth_change,
    third_change,
    third_micro_f1,
)

if TYPE_CHECKING:
    from georeset_corpus_assessment.landscape import Landscape


# The landscape-score thirds, lowest scores first.
THIRDS = ("bottom", "middle", "top")


type LandscapeEval = tuple[str, list[tuple[Variant, Landscape]]]


# The frequent classes followed per eval, in the class chart and the conclusion.
FOLLOWED_CLASSES = 6


# A class's F1 change between the bottom and top thirds this small reads as flat.
FLAT = 0.03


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


def eval_changes(evals: list[LandscapeEval]) -> str:
    """Say each eval's mean micro F1 change from the bottom tenth to the top one."""
    return " and ".join(
        f"{sum(tenth_change(tables) for _, tables in members) / len(members):+.2f}"
        f" on {short_heading(heading)}"
        for heading, members in evals
    )


def landscape_section(pools: list[Variant]) -> str:
    """Return the landscape-score charts, example photos and conclusion, or nothing."""
    evals = landscape_evals(pools)
    if not evals:
        return ""
    return f"""### Scores by landscape score

Does a caption say more about the land when its photo shows the land? Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}): high for open views of the land, low for close-ups, people, text and maps. Each photo pool's sample is ranked by it and cut into tenths of equal size, each scored on its own (level 1, 95% intervals) and not reweighted to one class mix.

What the photos of each tenth look like:

![Example photos of each tenth, from the lowest landscape scores to the highest.]({EXAMPLES_FIGURE})

*Figure: example photos of each tenth of the landscape score, from the lowest (left) to the highest (right).*

How the scores change from tenth to tenth:

![Micro and macro F1 of the language model per tenth, per eval and captioner, beside a baseline that answers each tenth's most frequent class.]({LANDSCAPE_FIGURE})

*Figure: micro and macro F1 at level 1 (0 to 1) of the language model per tenth of the landscape score, with 95% bootstrap intervals, per eval and captioner; the baseline answers each tenth's most frequent class.*

And class by class, for the frequent classes:

![F1 of each frequent true class per tenth, per eval and captioner.]({LANDSCAPE_CLASSES_FIGURE})

*Figure: F1 (0 to 1) of each frequent true class per tenth of the landscape score, per eval and captioner.*

{landscape_conclusion(evals)}

Each photo folder's card gives its scores and class mix per third; every tenth, level and class is in its `{LANDSCAPE_DIR}/` tables, and the example photos are credited in [`{EXAMPLES_CREDITS}`]({EXAMPLES_CREDITS}).
"""


def landscape_conclusion(evals: list[LandscapeEval]) -> str:
    """Sum up the charts: the overall change, each class's trend, the mix shift."""
    return (
        "**In short:** from the lowest to the highest tenth, micro F1 changes by "
        f"{eval_changes(evals)}. Within one class, from the bottom to the top third, "
        f"F1 {_trend_clauses(_class_trends(evals))}. Meanwhile the class mix shifts: "
        f"{_shifts(evals)}.{_verdict(evals)}"
    )


def _class_trends(evals: list[LandscapeEval]) -> dict[str, float]:
    """Return each eval's frequent classes, by name, with their mean third change."""
    return {
        class_name(members[0][1], identifier): _mean_third_change(members, identifier)
        for _, members in evals
        for identifier in frequent_classes(members[0][1], FOLLOWED_CLASSES)
    }


def _trend_clauses(trends: dict[str, float]) -> str:
    """Say which classes rise, stay flat (within ``FLAT``) and fall."""
    groups: dict[str, list[str]] = {"rises": [], "stays flat": [], "falls": []}
    for name, change in trends.items():
        groups[_trend(change)].append(name)
    return "; ".join(f"{verb} for {', '.join(names)}" for verb, names in groups.items() if names)


def _trend(change: float) -> str:
    if abs(change) <= FLAT:
        return "stays flat"
    return "rises" if change > 0 else "falls"


def _shifts(evals: list[LandscapeEval]) -> str:
    """Say, per eval, which class loses most photos from the bottom third to the top."""
    shifts = []
    for _, members in evals:
        identifier, bottom, top = shrinking_class(members[0][1])
        shifts.append(
            f"{class_name(members[0][1], identifier)} goes from {bottom:,} photos in "
            f"the bottom third to {top:,} in the top one"
        )
    return ", and ".join(shifts)


def _verdict(evals: list[LandscapeEval]) -> str:
    """Put part of an overall fall down to the mix when the shrinking classes are easy."""
    leaving = [_leaving(members[0][1]) for _, members in evals]
    if not _easy_classes_leave(evals, leaving):
        return ""
    scores = ", ".join(f"{name} {f1:.2f} against {overall:.2f} overall" for name, f1, overall in leaving)
    return (
        " In the bottom third the model scores better on those classes than on the"
        f" rest ({scores}), so their leaving pulls the score down: part of the"
        " overall fall is the class mix, not the captions."
    )


def _easy_classes_leave(evals: list[LandscapeEval], leaving: list[tuple[str, float, float]]) -> bool:
    falls = any(_falls(members) for _, members in evals)
    return falls and all(f1 > overall for _, f1, overall in leaving)


def _leaving(tables: Landscape) -> tuple[str, float, float]:
    """Return the shrinking class's name, its F1 and the micro F1 at the bottom."""
    identifier = shrinking_class(tables)[0]
    return (
        class_name(tables, identifier),
        class_f1(tables, identifier, 1),
        third_micro_f1(tables, 1),
    )


def _mean_third_change(members: list[tuple[Variant, Landscape]], identifier: str) -> float:
    changes = [change for _, tables in members if (change := third_change(tables, identifier)) is not None]
    return sum(changes) / len(changes) if changes else 0.0


def _falls(members: list[tuple[Variant, Landscape]]) -> bool:
    return sum(tenth_change(tables) for _, tables in members) < 0


def _thirds(tables: Landscape) -> pl.DataFrame:
    return tables.scores.filter(pl.col("binning") == "tercile", pl.col("level") == 1)


def pool_landscape_section(pool: Variant, tables: Landscape) -> str:
    """Return a photo pool's own section: its scores and class mix per third."""
    return f"""## Landscape score

Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}), as published with the [photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}): high for open views of the land, low for close-ups, people, text and maps. The sample is ranked by that score and cut into thirds of equal size, each scored on its own (micro and macro F1 at level 1, 95% intervals). The thirds are not reweighted to one class mix: `Gold classes` gives each third's most frequent classes, so a gap between thirds can come from easier classes as well as from better captions. Nearest neighbours are at the k with the best micro F1, on their own test photos. Every level, k and tenth, and a baseline that answers each part's most frequent class, are in `{LANDSCAPE_SCORES}`; every class of every part is in `{LANDSCAPE_GOLD}`, with the model's F1 on it in `{LANDSCAPE_CLASSES}`.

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
