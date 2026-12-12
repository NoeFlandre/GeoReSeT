"""The scores per source and the gold classes of each eval, from the pools' breakdown tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from georeset_corpus_assessment.card import (
    scored,
)
from georeset_corpus_assessment.comparison.pools import NONE

if TYPE_CHECKING:
    import polars as pl

# Slices smaller than this are marked on the card: their scores are indicative only.
SMALL_SLICE = 100


# Gold classes shown next to each source's scores.
GOLD_MIX = 3


def slice_cells(row: dict[str, Any] | None) -> list[str]:
    """Return a slice's size and its two scores, small slices marked."""
    if row is None:
        return [NONE] * 3
    scores = [scored(row, column) for column in ("micro_f1", "macro_f1")]
    if row["texts"] < SMALL_SLICE:
        return [f"{row['texts']:,} †", *(f"_{score}_" for score in scores)]
    return [f"{row['texts']:,}", *scores]


def gold_mix(gold: pl.DataFrame) -> str:
    """Return a source's most frequent gold classes and their shares."""
    return (
        ", ".join(
            f"`{identifier}` {share:.0%}"
            for identifier, share in gold.head(GOLD_MIX).select("identifier", "share").iter_rows()
        )
        or NONE
    )
