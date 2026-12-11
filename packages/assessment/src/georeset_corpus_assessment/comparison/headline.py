"""The root card's headline: the best pool of each eval, and the findings drawn from the scores."""

from __future__ import annotations

from typing import Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    EVALS,
    markdown_table,
    scored,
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


def headline_table(pools: list[Variant]) -> str:
    """Return one row per eval: its best pool's model, neighbours and baseline F1."""
    rows = []
    for heading, pool in _best_pools(pools):
        model, knn = level_one_row(pool), _knn_level_one(pool)
        rows.append(
            [
                f"{heading}<br>*{name_of(pool)}*",
                scored(model, "micro_f1"),
                scored(model, "macro_f1"),
                scored(knn, "micro_f1") if knn else NONE,
                scored(knn, "macro_f1") if knn else NONE,
                scored(model, "baseline_micro_f1"),
                scored(model, "baseline_macro_f1"),
            ]
        )
    header = [
        "Eval and best pool",
        "Language model, micro F1",
        "Macro F1",
        "Nearest neighbours, micro F1",
        "Macro F1",
        "Baseline, micro F1",
        "Macro F1",
    ]
    return markdown_table(header, rows)


def takeaways(pools: list[Variant]) -> str:
    """Return the findings in a few bullets, each computed from the scores."""
    best = [pool for _, pool in _best_pools(pools)]
    lines = [_baseline_takeaway(best), _knn_takeaway(best)]
    lines += [_label_takeaway(pools), _translation_takeaway(pools)]
    return "\n".join(f"- {line}" for line in lines if line)


def _baseline_takeaway(best: list[Variant]) -> str:
    rows = [level_one_row(pool) for pool in best]
    macro = sum(row["macro_f1"] > row["baseline_macro_f1"] for row in rows)
    micro = sum(row["micro_f1"] > row["baseline_micro_f1"] for row in rows)
    why = (
        ": it names rare classes that always answering the commonest one never does" if macro > micro else ""
    )
    return (
        f"**The language model beats the baseline on macro F1 in {macro} of "
        f"{len(rows)} evals**, and on micro F1 in {micro}{why}."
    )


def _knn_takeaway(best: list[Variant]) -> str:
    pairs = [(level_one_row(pool), knn) for pool in best if (knn := _knn_level_one(pool)) is not None]
    if not pairs:
        return ""
    wins = sum(knn["micro_f1"] > model["micro_f1"] for model, knn in pairs)
    return (
        f"**Nearest neighbours, with no language model, beat it on micro F1 in "
        f"{wins} of {len(pairs)} evals.**"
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
