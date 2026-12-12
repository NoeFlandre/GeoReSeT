"""The LFM and Gemma pools of one eval, scored again on the texts both samples hold.

Each labelling round has its own pool, so its 100,000 sentences are not quite the
other round's: about two thirds to three quarters of them are in both samples.
The published scores stay as they are, on each round's whole sample. This slice
adds the same scores on the shared texts alone, so the two labellers can also be
compared on identical sentences: micro and macro F1 at every level with their 95%
bootstrap intervals, for the language model and the nearest neighbours at every
k (on the shared texts of their test regions). Each of the two folders keeps its
own round's scores in ``analyses/shared/metrics.parquet``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.breakdown import breakdown
from georeset_corpus_assessment.layout import SHARED_DIR

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

SHARED_SCORES = f"{SHARED_DIR}/metrics.parquet"
_SHARED = "shared"


def shared_ids(first: pl.Series, second: pl.Series) -> pl.Series:
    """Return the ids of ``first`` that are also in ``second``, in ``first``'s order."""
    return first.filter(first.is_in(second.implode()))


def shared_scores(
    model: pl.DataFrame,
    knn: pl.DataFrame | None,
    ids: pl.Series,
    legend: Legend,
) -> pl.DataFrame:
    """Score the model's and the neighbours' answers on the texts of ``ids`` alone.

    ``model`` and ``knn`` are as for ``breakdown``. Neighbours none of whose test
    texts is shared are left out.
    """
    sources = pl.DataFrame({"id": ids, "source": _SHARED})
    kept = model.filter(pl.col("id").is_in(ids.implode()))
    near = None if knn is None else knn.filter(pl.col("id").is_in(ids.implode()))
    if near is not None and near.is_empty():
        near = None
    return breakdown(kept, near, sources, legend).by_source.drop("source")


def write_shared(folder: Path, scores: pl.DataFrame) -> Path:
    """Write the scores under ``folder``; return their path."""
    path = folder / SHARED_SCORES
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(path)
    return path


def read_shared(folder: Path) -> pl.DataFrame | None:
    """Read the scores of a folder, or ``None`` when it has none."""
    path = folder / SHARED_SCORES
    return pl.read_parquet(path) if path.exists() else None
