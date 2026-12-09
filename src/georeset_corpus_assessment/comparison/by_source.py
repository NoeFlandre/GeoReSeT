"""The scores per source and the gold classes of each eval, from the pools' breakdown tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment.breakdown import (
    ALL_SOURCES,
)
from georeset_corpus_assessment.card import (
    exhibit,
    markdown_table,
    scored,
)
from georeset_corpus_assessment.comparison.pools import NONE, Variant, best_k, eval_groups, name_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from georeset_corpus_assessment.breakdown import Breakdown


# Slices smaller than this are marked on the card: their scores are indicative only.
SMALL_SLICE = 100


# Gold classes shown next to each source's scores.
GOLD_MIX = 3


def breakdown_section(pools: list[Variant]) -> str:
    """Return the scores per source and the gold classes of each eval, or nothing.

    Only pools whose tables are computed are shown.
    """
    groups = eval_groups([pool for pool in pools if pool.breakdown is not None])
    if not groups:
        return ""
    by_source = _per_eval(
        groups,
        source_table,
        "Each source's slice of this eval's pools, model then nearest neighbours:",
        "one row per pool and source; F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets; "
        f"† and italics mark a slice of fewer than {SMALL_SLICE} texts; the gold classes are the three most "
        "frequent, with their share of class occurrences.",
    )
    gold = _per_eval(
        groups,
        gold_table,
        "The level-1 classes of this eval's pools, the most frequent first:",
        "one row per class; each cell is the class's share of all class occurrences in the pool's whole sample, "
        "then its number of texts in brackets; - where the pool never has it.",
    )
    return f"""
### Scores by source

Micro and macro F1 at level 1 on the texts of each source alone: OpenStreetMap descriptions, websites, Wikipedia and Wikivoyage for the corpus, the photo platform for photos. These are slices of the runs above, not new samples, so their sizes differ, and each interval is drawn from the slice's own texts: where two sources' intervals overlap, the card does not tell them apart. † marks a slice of fewer than {SMALL_SLICE} texts, its scores in italics: read them as indicative only. The sources also differ in the places they describe, so a score gap can come from easier gold classes rather than better text: `Gold classes` gives each source's most frequent level-1 classes in the model's sample, with their share of class occurrences. Nearest neighbours are at the k of the table above, on their own test set. Every level and k is in each folder's `breakdown/by_source.parquet`, and every class of every source in `breakdown/gold_labels.parquet`.

{by_source}

### Gold classes

How often each level-1 class is the truth in each pool's whole sample: share of all class occurrences, then the number of texts. A sentence's truth holds every class that covers at least 10% of its polygon, so one sentence can hold several classes; each class is counted once per text that holds it. A photo has exactly one class. Every level, and the neighbours' test set, is in each folder's `breakdown/gold_labels.parquet`.

{gold}
"""


def _per_eval(
    groups: list[tuple[str, list[Variant]]], table: Callable[[list[Variant]], str], intro: str, caption: str
) -> str:
    """Return one table per eval, under its heading, each with ``intro`` and ``caption``."""
    return "\n\n".join(
        f"#### {heading}\n\n{exhibit(intro, table(pools), caption)}" for heading, pools in groups
    )


def source_table(pools: list[Variant]) -> str:
    """Return each pool's level-1 scores per source, model then neighbours."""
    rows = [row for pool in pools if pool.breakdown is not None for row in _source_rows(pool, pool.breakdown)]
    return markdown_table(
        [
            "Pool",
            "Source",
            "Texts",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour texts",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )


def _source_rows(pool: Variant, tables: Breakdown) -> list[list[str]]:
    level_one = tables.by_source.filter(pl.col("level") == 1)
    model = level_one.filter(pl.col("method") == "model")
    knn = (
        level_one.filter(pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics))
        if pool.knn is not None
        else level_one.clear()
    )
    gold = _level_one_gold(tables)
    return [
        [
            name_of(pool) if index == 0 else "",
            row["source"],
            *slice_cells(row),
            gold_mix(gold.filter(pl.col("source") == row["source"])),
            *slice_cells(next(iter(knn.filter(pl.col("source") == row["source"]).to_dicts()), None)),
        ]
        for index, row in enumerate(model.to_dicts())
    ]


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


def gold_table(pools: list[Variant]) -> str:
    """Return the level-1 gold classes of the pools' samples, most frequent first."""
    tables = [(pool, pool.breakdown) for pool in pools if pool.breakdown is not None]
    gold = [_whole_sample_gold(table) for _, table in tables]
    names = [name_of(pool) for pool, _ in tables]
    return markdown_table(["Class", *names], _gold_rows(gold))


def _gold_rows(gold: list[pl.DataFrame]) -> list[list[str]]:
    """Return one row per class: its label, then its share in each pool."""
    return [
        [_class_label(identifier, name), *(_share(frame, identifier) for frame in gold)]
        for identifier, name in _classes(gold)
    ]


def _classes(gold: list[pl.DataFrame]) -> list[tuple[str, str | None]]:
    """Return the classes of every pool, the most texts first."""
    classes = (
        pl.concat(gold)
        .group_by("identifier", "name")
        .agg(pl.col("texts").sum())
        .sort(["texts", "identifier"], descending=[True, False])
    )
    return [(identifier, name) for identifier, name, _ in classes.iter_rows()]


def _level_one_gold(tables: Breakdown) -> pl.DataFrame:
    return tables.gold_labels.filter(pl.col("sample") == "model", pl.col("level") == 1)


def _whole_sample_gold(tables: Breakdown) -> pl.DataFrame:
    gold = _level_one_gold(tables)
    return gold.filter(pl.col("source") == ALL_SOURCES)


def _class_label(identifier: str, name: str | None) -> str:
    return f"`{identifier}` {name}" if name else f"`{identifier}`"


def _share(gold: pl.DataFrame, identifier: str) -> str:
    found = gold.filter(pl.col("identifier") == identifier)
    if found.is_empty():
        return NONE
    return f"{found['share'][0]:.1%} ({found['texts'][0]:,})"
