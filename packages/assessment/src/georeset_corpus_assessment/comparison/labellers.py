"""Does the land-use label matter, and the two labellers scored on the sentences they share."""

from __future__ import annotations

from typing import Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    markdown_table,
    scored,
)
from georeset_corpus_assessment.comparison.pools import (
    Variant,
    level_one_row,
    rows_at_k,
)
from georeset_corpus_assessment.knn import CARD_K
from georeset_corpus_assessment.shared import SHARED_SCORES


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
    k = CARD_K
    knn = rows_at_k(metrics, k).filter(pl.col("level") == 1).to_dicts()[0]
    rows = [_method_row(f"Nearest neighbours, k={k}, test sentences", knn["sentences"], knn)]
    on_shared = _shared_level_one(shared, "knn").filter(pl.col("k") == k).to_dicts()
    rows += [_method_row(f"Nearest neighbours, k={k}, shared test sentences", None, row) for row in on_shared]
    return rows


def _method_row(name: str, texts: int | None, row: dict[str, Any]) -> list[str]:
    count = row["texts"] if texts is None else texts
    return [name, f"{count:,}", scored(row, "micro_f1"), scored(row, "macro_f1")]
