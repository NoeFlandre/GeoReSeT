"""The root card's headline: the best pool of each eval, and the findings drawn from the scores."""

from __future__ import annotations

from typing import Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    EVALS,
    exhibit,
    markdown_table,
)
from georeset_corpus_assessment.comparison.pools import (
    NONE,
    Variant,
    best_k,
    by_landuse,
    corpus_members,
    level_one,
    level_one_row,
    name_of,
    originals,
    rows_at_k,
)


def _best_pools(pools: list[Variant]) -> list[tuple[str, Variant]]:
    """Return each eval's heading and its pool with the best model micro F1, L1.

    The matched English pools are controls for the translated runs, not part of
    the corpus: they are left out here and shown with the translated runs only.
    """
    best = []
    for task, unit, heading in EVALS:
        members = corpus_members(pools, task, unit)
        if members:
            top = max(members, key=lambda pool: level_one(pool, "micro_f1"))
            best.append((heading, top))
    return best


def _knn_level_one(pool: Variant) -> dict[str, Any] | None:
    """Return the neighbours' level-1 row at their best k, or None without them."""
    if pool.knn is None:
        return None
    at_k = rows_at_k(pool.knn.metrics, best_k(pool.knn.metrics))
    return at_k.filter(pl.col("level") == 1).to_dicts()[0]


# The headline's columns, after the eval: the predictors from the least to the most informed.
HEADLINE_HEADER = (
    "Eval and best pool",
    "Majority class",
    "Location only",
    "Text, nearest neighbours",
    "Words add",
    "Text, language model",
)


def headline_tables(pools: list[Variant]) -> str:
    """Return the level-1 micro F1 table, then the macro F1 table: one row per eval, each with its legend."""
    widest = widest_interval(pools)
    return "\n\n".join(
        exhibit(
            f"{name} F1 at level 1:",
            markdown_table(HEADLINE_HEADER, _headline_rows(pools, f"{name.lower()}_f1")),
            f"one row per eval, its best pool in italics; level-1 {name.lower()} F1 (0 to 1). Location only "
            "and nearest neighbours score the texts of the held-out regions, the other columns the whole "
            "sample; 'Words add' has its 95% paired bootstrap interval in brackets. Every other score has "
            f"its 95% bootstrap interval in the `results` config, none of them wider than ±{widest:.3f}.",
        )
        for name in ("Micro", "Macro")
    )


def _headline_rows(pools: list[Variant], metric: str) -> list[list[str]]:
    rows = []
    for heading, pool in _best_pools(pools):
        model, knn, location = level_one_row(pool), _knn_level_one(pool), _location_row(pool, metric)
        rows.append(
            [
                f"{heading}<br>*{name_of(pool)}*",
                f"{model[f'baseline_{metric}']:.3f}",
                f"{location['location']:.3f}" if location else NONE,
                f"{knn[metric]:.3f}" if knn else NONE,
                _gap(location) if location else NONE,
                f"{model[metric]:.3f}",
            ]
        )
    return rows


# The scores of a headline row that carry a 95% interval.
INTERVAL_SCORES = ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")


def widest_interval(pools: list[Variant]) -> float:
    """Return the largest half-width of the 95% intervals behind the headline's scores."""
    rows = [level_one_row(pool) for _, pool in _best_pools(pools)] + _knn_rows(pools)
    return max((width for row in rows for width in _half_widths(row)), default=0.0)


def _knn_rows(pools: list[Variant]) -> list[dict[str, Any]]:
    """Return the neighbours' level-1 row of each eval's best pool that has them."""
    return [row for _, pool in _best_pools(pools) if (row := _knn_level_one(pool)) is not None]


def _half_widths(row: dict[str, Any]) -> list[float]:
    return [(row[f"{c}_high"] - row[f"{c}_low"]) / 2 for c in INTERVAL_SCORES if f"{c}_low" in row]


def _location_row(pool: Variant, metric: str) -> dict[str, Any] | None:
    """Return the pool's level-1 text-against-location row for ``metric``, or None without it."""
    if pool.location is None:
        return None
    rows = pool.location.filter((pl.col("level") == 1) & (pl.col("metric") == metric)).to_dicts()
    return rows[0] if rows else None


def _gap(row: dict[str, Any]) -> str:
    return f"{row['gap']:+.3f} [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}]"


def takeaways(pools: list[Variant]) -> str:
    """Return the findings in a few bullets, each computed from the scores."""
    best = [pool for _, pool in _best_pools(pools)]
    lines = [_signal_takeaway(best), _words_takeaway(pools), _predictors_takeaway(best)]
    lines += [_label_takeaway(pools), _translation_takeaway(pools)]
    return "\n".join(f"- {line}" for line in lines if line)


def _signal_takeaway(best: list[Variant]) -> str:
    rows = [level_one_row(pool) for pool in best]
    knn = [row for pool in best if (row := _knn_level_one(pool)) is not None]
    neighbours = f", nearest neighbours in {_above_majority(knn)} of {len(knn)}" if knn else ""
    return (
        "**The texts carry signal about the land.** On macro F1, which weighs every class alike, the "
        f"language model beats the majority class in {_above_majority(rows)} of {len(rows)} evals{neighbours}."
    )


def _above_majority(rows: list[dict[str, Any]]) -> int:
    """Return how many rows score above their majority class on macro F1."""
    return sum(row["macro_f1"] > row["baseline_macro_f1"] for row in rows)


def _location_gaps(pools: list[Variant], metric: str) -> list[float]:
    """Return each pool's level-1 text-minus-location gap on ``metric``, for the pools that have one."""
    return [row["gap"] for pool in pools if (row := _location_row(pool, metric)) is not None]


def _words_takeaway(pools: list[Variant]) -> str:
    gaps, macro = _location_gaps(pools, "micro_f1"), _location_gaps(pools, "macro_f1")
    if not gaps:
        return ""
    return (
        "**The words add to the place.** Nearest neighbours by text beat nearest neighbours by location "
        f"alone on micro F1 in {sum(gap > 0 for gap in gaps)} of {len(gaps)} pools, by {min(gaps):+.3f} to "
        f"{max(gaps):+.3f}, so the score is not only geography; on macro F1 by {min(macro):+.3f} to "
        f"{max(macro):+.3f}."
    )


def _predictors_takeaway(best: list[Variant]) -> str:
    pairs = [(level_one_row(pool), knn) for pool in best if (knn := _knn_level_one(pool)) is not None]
    if not pairs:
        return ""
    wins = sum(knn["micro_f1"] > model["micro_f1"] for model, knn in pairs)
    return (
        "**Two ways to read a text.** Nearest neighbours, which learn from texts of other regions, score "
        f"above the zero-shot language model, which learns nothing, on micro F1 in {wins} of {len(pairs)} evals."
    )


def _label_gaps(pools: list[Variant]) -> list[float]:
    """Return yes minus no model micro F1 at level 1, per eval and labeller."""
    pairs = [
        by_landuse(originals(pools, task, unit), labelling_round)
        for task, unit, _ in EVALS
        for labelling_round in settings.LABELLER_NAMES
    ]
    return [
        level_one(pair["yes"], "micro_f1") - level_one(pair["no"], "micro_f1")
        for pair in pairs
        if {"yes", "no"} <= pair.keys()
    ]


def _label_takeaway(pools: list[Variant]) -> str:
    gaps = _label_gaps(pools)
    if not gaps:
        return ""
    claim = "say more about the land" if min(gaps) > 0 else "against the others"
    return (
        f"**Sentences labelled as describing land use {claim}**: "
        f"micro F1 {min(gaps):+.3f} to {max(gaps):+.3f} against the other "
        "sentences, per eval and labeller."
    )


def _translation_gaps(pools: list[Variant]) -> list[float]:
    """Return translated minus matched English model micro F1, per eval and round."""
    translated, matched = _by_eval(pools, "translated"), _by_eval(pools, "matched")
    return [
        level_one(run, "micro_f1") - level_one(matched[key], "micro_f1")
        for key, run in translated.items()
        if key in matched
    ]


def _by_eval(pools: list[Variant], sentences: str) -> dict[tuple[str, str], Variant]:
    """Return the pools of one kind of sentences, by task and labelling round."""
    return {(pool.task, pool.labelling_round): pool for pool in pools if pool.sentences == sentences}


def _translation_takeaway(pools: list[Variant]) -> str:
    gaps = _translation_gaps(pools)
    if not gaps:
        return ""
    return (
        "**Machine-translated sentences**, against English sentences of the same "
        f"cells: micro F1 {min(gaps):+.3f} to {max(gaps):+.3f}."
    )
