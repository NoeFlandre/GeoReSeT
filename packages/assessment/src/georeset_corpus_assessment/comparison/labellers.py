"""Does the land-use label matter, and the two labellers scored on the sentences they share."""

from __future__ import annotations

from typing import Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    EVALS,
    MEANING,
    SENTENCES,
    markdown_table,
    scored,
)
from georeset_corpus_assessment.comparison.pools import (
    Variant,
    best_k,
    by_landuse,
    eval_members,
    level_one_row,
    originals,
    rows_at_k,
)
from georeset_corpus_assessment.shared import SHARED_SCORES


def relevance_section(pools: list[Variant]) -> str:
    """Return the yes pool against the no pool of each labeller, or nothing."""
    rows = [
        _relevance_row(heading, name, pair["yes"], pair["no"])
        for task, unit, heading in EVALS
        for labelling_round, name in settings.LABELLER_NAMES.items()
        if {"yes", "no"} <= (pair := by_landuse(originals(pools, task, unit), labelling_round)).keys()
    ]
    if not rows:
        return ""
    table = markdown_table(
        [
            "Eval",
            "Labeller",
            "Micro F1, yes",
            "Micro F1, no",
            "Difference",
            "Macro F1, yes",
            "Macro F1, no",
            "Difference",
        ],
        rows,
    )
    return f"""
### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

{table}

*Table: one row per eval and labeller; F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets; the difference is `yes` minus `no`.*
"""


def _relevance_row(heading: str, name: str, yes: Variant, no: Variant) -> list[str]:
    cells = [heading, name]
    yes_row, no_row = level_one_row(yes), level_one_row(no)
    for column in ("micro_f1", "macro_f1"):
        difference = yes_row[column] - no_row[column]
        cells += [
            scored(yes_row, column),
            scored(no_row, column),
            f"{difference:+.3f}",
        ]
    return cells


def shared_section(pools: list[Variant]) -> str:
    """Return both labellers' scores on the sentences their samples share, or nothing.

    One row per eval and kind of sentence that has the two labellers' pools.
    """
    rows = [
        _shared_row(heading, pair)
        for task, unit, heading in EVALS
        for pair in _labeller_pairs(pools, task, unit)
    ]
    if not rows:
        return ""
    lfm, gemma = settings.LABELLER_NAMES.values()
    table = markdown_table(["Eval", "Sentences", "Shared", lfm, gemma, "Difference"], rows)
    return f"""
### Same sentences for both labellers

Each labeller's pool gives it its own sample, so the two labellers' rows above score partly different sentences. Here both are scored on the sentences their two samples share: micro F1 at level 1 of the language model. Each folder's card has every score on them.

{table}

*Table: one row per eval and kind of sentence; 'Shared' counts the sentences both samples hold; micro F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets; the difference is LFM minus Gemma.*
"""


def _labeller_pairs(pools: list[Variant], task: str, unit: str) -> list[tuple[Variant, Variant]]:
    """Return the (LFM, Gemma) pools of one eval with shared scores, per kind."""
    rounds = list(settings.LABELLER_NAMES)
    by_kind: dict[tuple[str, str], dict[str, Variant]] = {}
    for pool in eval_members(pools, task, unit):
        if pool.shared is not None:
            kind = by_kind.setdefault((pool.landuse, pool.sentences), {})
            kind[pool.labelling_round] = pool
    return [(kind[rounds[0]], kind[rounds[1]]) for kind in by_kind.values() if len(kind) == len(rounds)]


def _shared_row(heading: str, pair: tuple[Variant, Variant]) -> list[str]:
    first, second = (_shared_model(pool) for pool in pair)
    return [
        heading,
        f"{MEANING[pair[0].landuse]}{SENTENCES[pair[0].sentences][0]}",
        f"{first['texts']:,}",
        scored(first, "micro_f1"),
        scored(second, "micro_f1"),
        f"{first['micro_f1'] - second['micro_f1']:+.3f}",
    ]


def _shared_model(pool: Variant) -> dict[str, Any]:
    """Return the language model's level-1 scores on the shared sentences."""
    assert pool.shared is not None  # noqa: S101
    return _shared_level_one(pool.shared, "model").to_dicts()[0]


def _shared_level_one(shared: pl.DataFrame, method: str) -> pl.DataFrame:
    return shared.filter(pl.col("level") == 1, pl.col("method") == method)


def pool_shared_section(pool: Variant, shared: pl.DataFrame) -> str:
    """Return a sentence pool's own section: its scores on the shared sentences."""
    other = next(
        name
        for labelling_round, name in settings.LABELLER_NAMES.items()
        if labelling_round != pool.labelling_round
    )
    full = level_one_row(pool)
    rows = [
        _method_row("Language model, whole sample", full["sentences"], full),
        _method_row(
            "Language model, shared sentences",
            None,
            _shared_level_one(shared, "model").to_dicts()[0],
        ),
    ]
    if pool.knn is not None:
        rows += _knn_shared_rows(pool.knn.metrics, shared)
    table = markdown_table(["Method", "Sentences", "Micro F1", "Macro F1"], rows)
    return f"""## Same sentences as the other labeller

{other} labelled the corpus too, and its pool for this eval gives a sample that shares only part of this one's sentences. To compare the two labellers on identical text, this pool is scored again on the shared sentences alone (level 1, 95% intervals), beside its scores on its whole sample. All levels and k are in `{SHARED_SCORES}`.

{table}

*Table: one row per method and set of sentences; F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets.*

"""


def _knn_shared_rows(metrics: pl.DataFrame, shared: pl.DataFrame) -> list[list[str]]:
    """Return the neighbours' rows: on their test set, then on its shared part."""
    k = best_k(metrics)
    knn = rows_at_k(metrics, k).filter(pl.col("level") == 1).to_dicts()[0]
    rows = [_method_row(f"Nearest neighbours, k={k}, test sentences", knn["sentences"], knn)]
    on_shared = _shared_level_one(shared, "knn").filter(pl.col("k") == k).to_dicts()
    rows += [_method_row(f"Nearest neighbours, k={k}, shared test sentences", None, row) for row in on_shared]
    return rows


def _method_row(name: str, texts: int | None, row: dict[str, Any]) -> list[str]:
    count = row["texts"] if texts is None else texts
    return [name, f"{count:,}", scored(row, "micro_f1"), scored(row, "macro_f1")]
