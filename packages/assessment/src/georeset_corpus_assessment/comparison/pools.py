"""What the root card reads from one pool's run, and the pools of each eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    pool_name,
)
from georeset_corpus_assessment.publish import (
    variant_prefix,
)

if TYPE_CHECKING:
    from georeset_corpus_assessment.breakdown import Breakdown
    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.landscape import Landscape
    from georeset_corpus_assessment.scoring import Summary


# A table cell with nothing to show.
NONE = "-"
# Levels each task is scored at: EUNIS is a three-level tree, WorldCover is flat.
LEVELS = {"eunis": (1, 2, 3), "worldcover": (1,)}


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    ``folder`` is the pool's folder on the Hub; empty means the land-use pool's.
    ``breakdown`` holds its scores per source and gold class counts, once computed.
    ``source_revision`` is the dataset revision its texts were read at; empty means
    the pinned corpus revision.
    ``landscape`` holds a photo pool's scores per landscape-score bin, once computed.
    ``shared`` holds a sentence pool's scores on the sentences its sample shares
    with the other labeller's, once computed.
    ``location`` holds its nearest neighbours by text against by location alone, per
    test text (``location.gap``), once computed.
    ``held_out`` holds the model's scores on the nearest neighbours' test texts alone
    (``held_out.held_out_scores``), once computed.
    ``balanced`` holds its level-1 scores against its paired group, on the cells both hold
    and at one class mix (``balanced.balanced_scores``), once computed.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    folder: str = ""
    task: str = "eunis"
    unit: str = "sentence"
    captioner: str = ""
    sentences: str = "original"
    breakdown: Breakdown | None = None
    source_revision: str = ""
    landscape: Landscape | None = None
    shared: pl.DataFrame | None = None
    location: pl.DataFrame | None = None
    held_out: pl.DataFrame | None = None
    balanced: pl.DataFrame | None = None

    @property
    def prefix(self) -> str:
        """Return the pool's folder, ending with a slash."""
        return self.folder or variant_prefix(self.landuse, self.labelling_round)


# --- The pools of each eval ---------------------------------------------------


def eval_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return the pools of one eval, in the order given."""
    return [pool for pool in pools if pool.task == task and pool.unit == unit]


def originals(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools of sentences as written: no translated or matched."""
    return [pool for pool in eval_members(pools, task, unit) if pool.sentences == "original"]


def corpus_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools without the matched English controls."""
    return [pool for pool in eval_members(pools, task, unit) if pool.sentences != "matched"]


def by_landuse(pools: list[Variant], labelling_round: str) -> dict[str, Variant]:
    """Return one labelling round's pools by land-use label (``yes``, ``no``)."""
    return {pool.landuse: pool for pool in pools if pool.labelling_round == labelling_round}


# --- One pool's names and scores -------------------------------------------------


def name_of(pool: Variant) -> str:
    """Return the pool's name for the tables and maps."""
    return pool_name(
        pool.unit,
        pool.landuse,
        labelling_round=pool.labelling_round,
        captioner=pool.captioner,
        sentences=pool.sentences,
    )


def full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    """Return the model's scores on the whole sample: the rows of the largest prefix."""
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())


def level_one_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores on the pool's whole sample."""
    full = full_run(pool.metrics)
    return full.filter(pl.col("level") == 1).to_dicts()[0]


def paired_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores against its paired group, on shared cells at one class mix.

    Those are ``balanced`` once computed, else the scores on the whole sample.
    """
    if pool.balanced is None:
        return level_one_row(pool)
    return pool.balanced.to_dicts()[0]


def compared_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores on the texts the nearest neighbours score.

    Those are the texts of the held-out regions once ``held_out`` is computed, else the
    whole sample.
    """
    if pool.held_out is None:
        return level_one_row(pool)
    return pool.held_out.filter(pl.col("level") == 1).to_dicts()[0]


def level_one(pool: Variant, column: str) -> float:
    """Return one of the model's level-1 scores on the pool's whole sample."""
    return float(level_one_row(pool)[column])


def best_k(metrics: pl.DataFrame) -> int:
    """Return the k with the best micro F1 at level 1, the smallest on a tie."""
    level_one = metrics.filter(pl.col("level") == 1)
    return int(level_one.sort(["micro_f1", "k"], descending=[True, False])["k"][0])


def rows_at_k(metrics: pl.DataFrame, k: int) -> pl.DataFrame:
    """Return the nearest neighbours' scores at one k."""
    return metrics.filter(pl.col("k") == k)
