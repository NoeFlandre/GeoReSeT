"""Slices of a finished eval: its scores per source, and the gold it is scored on.

Each pool folder gets two small tables under ``analyses/breakdown/``, computed from its
predictions alone, with no new model run:

- ``by_source.parquet``: micro and macro F1 per source of the texts (corpus:
  ``wikipedia``, ``website``, ``wikivoyage``, ``osm_description``; photos: the
  platform), at every level, for the language model and for the nearest
  neighbours at every k. ``texts`` is the size of each slice, and each score has
  its 95% percentile bootstrap interval (``*_low``, ``*_high``; 1,000 resamples of
  the slice's texts, fixed seed), so thin slices show as wide intervals.
- ``gold_labels.parquet``: how often each class is the truth, at every level, in
  the language model's sample (``model``) and in the neighbours' test set (``knn``),
  over all texts (``source`` is ``all``) and per source, so a source's scores can be
  read against the classes it is scored on. A sentence's truth can hold several
  classes: each class is counted once per text that holds it. ``share`` is over all
  class occurrences (it sums to 1), ``share_of_texts`` over the texts (it can sum
  to more).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.layout import BREAKDOWN_DIR
from georeset_corpus_assessment.metrics import bootstrap_levels, score_levels
from georeset_corpus_assessment.scoring import label_sets

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

ANSWER_COLUMNS = ["id", "gold_identifiers", "predicted"]
BY_SOURCE = f"{BREAKDOWN_DIR}/by_source.parquet"
GOLD_LABELS = f"{BREAKDOWN_DIR}/gold_labels.parquet"
# The ``source`` of the gold counts over every text of a sample.
ALL_SOURCES = "all"
BY_SOURCE_SCHEMA = {
    "method": pl.String,
    "k": pl.Int64,
    "source": pl.String,
    "level": pl.Int64,
    "texts": pl.Int64,
    "micro_f1": pl.Float64,
    "micro_f1_low": pl.Float64,
    "micro_f1_high": pl.Float64,
    "macro_f1": pl.Float64,
    "macro_f1_low": pl.Float64,
    "macro_f1_high": pl.Float64,
}
GOLD_SCHEMA = {
    "sample": pl.String,
    "source": pl.String,
    "level": pl.Int64,
    "identifier": pl.String,
    "name": pl.String,
    "texts": pl.Int64,
    "share": pl.Float64,
    "share_of_texts": pl.Float64,
}


@dataclass(frozen=True)
class Breakdown:
    """A pool's scores per source and its gold class counts."""

    by_source: pl.DataFrame
    gold_labels: pl.DataFrame


def photo_sources(ids: pl.Series) -> pl.DataFrame:
    """Return each photo's source: the platform its id starts with."""
    return pl.DataFrame({"id": ids}).with_columns(source=pl.col("id").str.split("/").list.first())


def read_answers(predictions: Path, knn: Path) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Read the answers to slice: the model's, and the neighbours' if they exist."""
    model = pl.read_parquet(predictions, columns=ANSWER_COLUMNS)
    if not knn.exists():
        return model, None
    return model, pl.read_parquet(knn, columns=[*ANSWER_COLUMNS, "k"])


def breakdown(
    model: pl.DataFrame,
    knn: pl.DataFrame | None,
    sources: pl.DataFrame,
    legend: Legend,
) -> Breakdown:
    """Slice the language model's and the neighbours' answers of one pool.

    ``model`` and ``knn`` hold ``id``, ``gold_identifiers`` and ``predicted`` (and
    ``k`` for ``knn``); ``sources`` maps every ``id`` to its ``source``.
    """
    groups, gold = _samples(_with_source(model, sources), knn, sources)
    return Breakdown(
        pl.DataFrame(
            [row for group in groups for row in _by_source(*group, legend)],
            schema=BY_SOURCE_SCHEMA,
            orient="row",
        ),
        pl.DataFrame(
            _gold_rows(gold, legend),
            schema=GOLD_SCHEMA,
            orient="row",
        ),
    )


def _samples(
    model: pl.DataFrame, knn: pl.DataFrame | None, sources: pl.DataFrame
) -> tuple[list[tuple[str, int | None, pl.DataFrame]], list[tuple[str, pl.DataFrame]]]:
    """Return the answers to score per source, and the samples to count gold in.

    The neighbours are scored at every k; their gold is counted once, at the first.
    """
    if knn is None:
        return [("model", None, model)], [("model", model)]
    knn = _with_source(knn, sources)
    ks = sorted(knn["k"].unique().to_list())
    at = {k: knn.filter(pl.col("k") == k) for k in ks}
    return (
        [("model", None, model), *(("knn", k, rows) for k, rows in at.items())],
        [("model", model), ("knn", at[ks[0]])],
    )


def write_breakdown(folder: Path, tables: Breakdown) -> list[Path]:
    """Write the two tables under ``folder``; return their paths."""
    paths = [folder / BY_SOURCE, folder / GOLD_LABELS]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    tables.by_source.write_parquet(paths[0])
    tables.gold_labels.write_parquet(paths[1])
    return paths


def read_breakdown(folder: Path) -> Breakdown | None:
    """Read the tables of a pool folder, or ``None`` when it has none yet."""
    if not (folder / BY_SOURCE).exists():
        return None
    return Breakdown(pl.read_parquet(folder / BY_SOURCE), pl.read_parquet(folder / GOLD_LABELS))


def _with_source(rows: pl.DataFrame, sources: pl.DataFrame) -> pl.DataFrame:
    joined = rows.join(sources.select("id", "source"), on="id", how="left")
    missing = joined["source"].null_count()
    if missing:
        noun = "text has" if missing == 1 else "texts have"
        message = f"{missing} {noun} no source"
        raise ValueError(message)
    return joined


def _gold_rows(samples: list[tuple[str, pl.DataFrame]], legend: Legend) -> list[tuple[object, ...]]:
    """Return the gold counts of each sample, over all its texts, then per source."""
    return [
        row
        for sample, rows in samples
        for source, part in _parts(rows)
        for row in _gold(sample, source, part, legend)
    ]


def _parts(rows: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    """Return all the rows, then each source's, the largest source first."""
    sizes = rows.group_by("source").len().sort(["len", "source"], descending=[True, False])
    return [
        (ALL_SOURCES, rows),
        *((source, rows.filter(pl.col("source") == source)) for source in sizes["source"]),
    ]


def _by_source(method: str, k: int | None, rows: pl.DataFrame, legend: Legend) -> list[tuple[object, ...]]:
    out: list[tuple[object, ...]] = []
    for source, part in _parts(rows)[1:]:
        gold, predicted = (
            label_sets(part["gold_identifiers"]),
            label_sets(part["predicted"]),
        )
        scores = score_levels(legend, gold, predicted)
        intervals = bootstrap_levels(legend, gold, predicted)
        out += [
            (
                method,
                k,
                source,
                level,
                part.height,
                scores[level].micro_f1,
                intervals[level][0].low,
                intervals[level][0].high,
                scores[level].macro_f1,
                intervals[level][1].low,
                intervals[level][1].high,
            )
            for level in legend.levels
        ]
    return out


def _gold(sample: str, source: str, rows: pl.DataFrame, legend: Legend) -> list[tuple[object, ...]]:
    gold = label_sets(rows["gold_identifiers"])
    out: list[tuple[object, ...]] = []
    for level in legend.levels:
        counts = Counter(label for labels in gold for label in legend.roll_up(labels, level))
        total = sum(counts.values())
        out += [
            (
                sample,
                source,
                level,
                label,
                legend.name_of(label),
                count,
                count / total,
                count / rows.height,
            )
            for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]
    return out
