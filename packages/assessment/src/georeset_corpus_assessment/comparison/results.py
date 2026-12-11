"""Every method's micro and macro F1 at every level, one table per eval, pool by pool."""

from __future__ import annotations

import polars as pl

from georeset_corpus_assessment.card import (
    exhibit,
    markdown_table,
    scored,
)
from georeset_corpus_assessment.comparison.pools import (
    LEVELS,
    Variant,
    best_k,
    eval_groups,
    full_run,
    name_of,
    rows_at_k,
)

_METRICS = ("micro", "macro")


def results_section(pools: list[Variant]) -> str:
    """Return one table per eval that has pools, under its heading."""
    return "\n\n".join(
        f"### {heading}\n\n{results_exhibit(members)}" for heading, members in eval_groups(pools)
    )


def results_exhibit(pools: list[Variant]) -> str:
    """Return the ``results_table`` of one eval's pools with its intro and caption."""
    levels = LEVELS[pools[0].task]
    notes = ["one row per method of each pool, each cell F1 with its 95% interval in brackets"]
    if len(levels) > 1:
        notes.append(f"L1 to L{levels[-1]} are the levels of the class tree")
    if any(pool.knn is not None for pool in pools):
        notes.append("the nearest neighbours use the k with the best micro F1 at level 1")
    return exhibit(
        "Micro and macro F1 (0 to 1, higher is better) of each pool and method, with 95% bootstrap intervals:",
        results_table(pools),
        "; ".join(notes) + ".",
    )


def results_table(pools: list[Variant]) -> str:
    """Return every method's micro and macro F1 at every level, pool by pool.

    Each pool shows the language model and its baseline, then, when it has them, the
    nearest neighbours at the k with the best micro F1 at level 1, per text and per
    place, with the baseline of their own test set.
    """
    levels = LEVELS[pools[0].task]
    header = ["Pool", "Method", *_score_names(levels)]
    rows = [row for pool in pools for row in _pool_rows(pool, levels)]
    return markdown_table(header, rows)


def _score_names(levels: tuple[int, ...]) -> list[str]:
    if len(levels) == 1:
        return [f"{metric.capitalize()} F1" for metric in _METRICS]
    return [f"{metric.capitalize()} F1, L{level}" for metric in _METRICS for level in levels]


def _pool_rows(pool: Variant, levels: tuple[int, ...]) -> list[list[str]]:
    full = full_run(pool.metrics)
    methods = [
        ("Language model", full, ""),
        ("Baseline: most common class", full, "baseline_"),
    ]
    if pool.knn is not None:
        k = best_k(pool.knn.metrics)
        methods.append((f"Nearest neighbours, k={k}", rows_at_k(pool.knn.metrics, k), ""))
        if pool.places is not None:
            places = pool.places.metrics.filter(pl.col("bucket") == "all")
            methods.append((f"Nearest neighbours per place, k={k}", rows_at_k(places, k), ""))
        methods.append(("Baseline on the neighbour test", rows_at_k(pool.knn.metrics, k), "baseline_"))
    return [
        [
            name_of(pool) if index == 0 else "",
            method,
            *_scores(frame, prefix, levels),
        ]
        for index, (method, frame, prefix) in enumerate(methods)
    ]


def _scores(frame: pl.DataFrame, prefix: str, levels: tuple[int, ...]) -> list[str]:
    rows = {row["level"]: row for row in frame.to_dicts()}
    return [scored(rows[level], f"{prefix}{metric}_f1") for metric in _METRICS for level in levels]
