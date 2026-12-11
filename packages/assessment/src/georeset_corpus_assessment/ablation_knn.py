"""Run the nearest-neighbour evaluations again without each filter's sentences.

Rescoring published answers (``ablation.rescore``) only takes flagged sentences out
of the test side: their neighbours were found among every pool sentence. Here the
neighbours are searched again, so a filter also acts on the neighbour pool:

- **knn:** each test sentence against the kept sentences of the other regions. The
  test sentences are fixed for every arm: those of the sample that no filter flags.
- **knn_places:** each test place (an OpenStreetMap polygon), its vector the mean of
  its kept sentences, against the places built from the kept sentences elsewhere.
  The test places are fixed too: those that keep a sentence in every arm.

The arms and their comparison are those of ``ablation``: the filter, the unfiltered
pool, and controls that drop as many pool sentences at random, or as many in each
stratum (training or test side, source, level-1 gold classes). Each arm is one
search, so fewer control draws are taken than in a rescoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from georeset_corpus_assessment.ablation import (
    Arm,
    contrast,
    control_keeps,
    flatten,
    level_counts,
    strata,
    with_holm,
)
from georeset_corpus_assessment.filters import FILTERS
from georeset_corpus_assessment.knn import evaluate
from georeset_corpus_assessment.metrics import RESAMPLES
from georeset_corpus_assessment.places import to_places
from georeset_corpus_assessment.scoring import label_sets
from georeset_corpus_assessment.settings import SEED

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from georeset_corpus_assessment.knn import Nearest, Sets
    from georeset_corpus_assessment.legend import Legend

# Control draws of each kind per filter: each draw is a search of its own.
RERUN_DRAWS = 10
METHODS = ("knn", "knn_places")
_TRAIN, _TEST_AREA = "train", "test_area"


@dataclass(frozen=True)
class _Masks:
    """One filter's kept pool rows: the filter's own, then its random and matched draws."""

    filtered: NDArray[np.bool_]
    random: NDArray[np.bool_]
    matched: NDArray[np.bool_]

    def all(self) -> NDArray[np.bool_]:
        """Return every arm's kept rows, one row per arm."""
        return np.vstack([self.filtered[None], self.random, self.matched])


def surviving(groups: NDArray[np.int64], keeps: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return, per group, whether every row of ``keeps`` keeps at least one of its members."""
    size = groups.max() + 1
    return np.logical_and.reduce([np.bincount(groups[keep], minlength=size) > 0 for keep in keeps])


def rerun(
    sets: Sets,
    flags: pl.DataFrame,
    legend: Legend,
    *,
    nearest: Nearest,
    k: int,
    draws: int = RERUN_DRAWS,
    resamples: int = RESAMPLES,
) -> pl.DataFrame:
    """Return the ablation of every filter on both nearest-neighbour methods, at ``k``.

    ``flags`` comes from ``filters.corpus_flags``; pool sentences without flags are
    kept in every arm.
    """
    pool = _pool(sets, flags)
    groups = strata(
        (pool["side"] + "/" + pool["source"]).to_list(), label_sets(pool["gold_identifiers"]), legend
    )
    masks = {name: _masks(pool[name].to_numpy(), groups, draws) for name in FILTERS}
    searches = (
        _sentence_run(pool, _clean_test(sets.test, flags), nearest, k),
        _place_run(pool, sets.test, masks, nearest, k),
    )
    runs = dict(zip(METHODS, searches, strict=True))
    records = [
        record
        for method, run in runs.items()
        for name, by_level in _compare(run, masks, pool.height, legend, resamples).items()
        for record in flatten({"method": method, "filter": name}, by_level)
    ]
    return with_holm(pl.DataFrame(records), ["method", "level", "metric"])


def _pool(sets: Sets, flags: pl.DataFrame) -> pl.DataFrame:
    """Return the training and test-area sentences, with their side, source and flags."""
    sides = [
        sets.train.with_columns(side=pl.lit(_TRAIN)),
        sets.test_area.with_columns(side=pl.lit(_TEST_AREA)),
    ]
    columns = ["id", "polygon_id", "gold_identifiers", "vector", "side"]
    rows = pl.concat([side.select(columns) for side in sides])
    joined = rows.join(flags, on="id", how="left", maintain_order="left")
    return joined.with_columns(
        pl.col("source").fill_null("unknown"), *(pl.col(name).fill_null(False) for name in FILTERS)
    )


def _masks(drop: NDArray[np.bool_], groups: NDArray[np.int64], draws: int) -> _Masks:
    lone = np.zeros(drop.size, dtype=np.int64)
    return _Masks(~drop, control_keeps(lone, drop, draws, SEED), control_keeps(groups, drop, draws, SEED))


def _clean_test(test: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
    """Return the test sentences that no filter flags."""
    flagged = flags.filter(pl.any_horizontal(*FILTERS))["id"]
    clean = test.filter(~pl.col("id").is_in(flagged.implode()))
    if clean.is_empty():
        message = "no test sentence is left once every filter's sentences are out"
        raise ValueError(message)
    return clean


def _sentence_run(
    pool: pl.DataFrame, test: pl.DataFrame, nearest: Nearest, k: int
) -> Callable[[NDArray[np.bool_]], pl.DataFrame]:
    """Return the sentence search on kept pool rows: the fixed test against the kept training rows."""
    train = pool["side"].to_numpy() == _TRAIN

    def run(keep: NDArray[np.bool_]) -> pl.DataFrame:
        neighbours = pool.filter(pl.Series(train & keep))
        return evaluate(neighbours, test, nearest=nearest, ks=(k,))[0]

    return run


def _place_run(
    pool: pl.DataFrame, test: pl.DataFrame, masks: dict[str, _Masks], nearest: Nearest, k: int
) -> Callable[[NDArray[np.bool_]], pl.DataFrame]:
    """Return the place search on a set of kept pool rows, over the places every arm keeps."""
    tested = pool["polygon_id"].is_in(test["polygon_id"].implode()).to_numpy()
    test_side = (pool["side"].to_numpy() == _TEST_AREA) & tested
    _, codes = np.unique(pool["polygon_id"].to_numpy(), return_inverse=True)
    arms = np.vstack([test_side[None], *(mask.all() & test_side for mask in masks.values())])
    fixed = surviving(codes, arms)[codes] & test_side
    train = (pool["side"].to_numpy() == _TRAIN) & ~tested

    def run(keep: NDArray[np.bool_]) -> pl.DataFrame:
        places = to_places(pool.filter(pl.Series(fixed & keep)))
        neighbours = to_places(pool.filter(pl.Series(train & keep)))
        return evaluate(neighbours, places, nearest=nearest, ks=(k,))[0]

    return run


def _compare(
    run: Callable[[NDArray[np.bool_]], pl.DataFrame],
    masks: dict[str, _Masks],
    rows: int,
    legend: Legend,
    resamples: int,
) -> dict[str, dict[int, dict[str, dict[str, float]]]]:
    """Return, per filter and level, the comparison of its arms on one method."""
    unfiltered = _counts(run(np.ones(rows, dtype=bool)), legend)
    return {name: _compare_filter(run, mask, unfiltered, legend, resamples) for name, mask in masks.items()}


def _compare_filter(
    run: Callable[[NDArray[np.bool_]], pl.DataFrame],
    mask: _Masks,
    unfiltered: dict[int, NDArray[np.float32]],
    legend: Legend,
    resamples: int,
) -> dict[int, dict[str, dict[str, float]]]:
    """Return one filter's comparison at every level: one search per arm, scored at all levels."""
    filtered = _counts(run(mask.filtered), legend)
    random, matched = _searched(run, mask.random, legend), _searched(run, mask.matched, legend)
    removed = int((~mask.filtered).sum())
    return {
        level: _with_removed(
            contrast(
                filtered=_arm(filtered[level]),
                unfiltered=_arm(unfiltered[level]),
                random=_arms(random, level),
                matched=_arms(matched, level),
                resamples=resamples,
            ),
            removed,
        )
        for level in legend.levels
    }


def _searched(
    run: Callable[[NDArray[np.bool_]], pl.DataFrame], keeps: NDArray[np.bool_], legend: Legend
) -> list[dict[int, NDArray[np.float32]]]:
    """Return the label counts of one search per control draw."""
    return [_counts(run(keep), legend) for keep in keeps]


def _arms(draws: list[dict[int, NDArray[np.float32]]], level: int) -> list[Arm]:
    return [_arm(draw[level]) for draw in draws]


def _counts(predictions: pl.DataFrame, legend: Legend) -> dict[int, NDArray[np.float32]]:
    """Return the label counts of a run's predictions at every level."""
    return level_counts(
        label_sets(predictions["gold_identifiers"]), label_sets(predictions["predicted"]), legend
    )


def _arm(counts: NDArray[np.float32]) -> Arm:
    """Return an arm that scores every test text: the arms differ in their answers."""
    return Arm(counts, np.ones((1, counts.shape[0]), dtype=bool))


def _with_removed(result: dict[str, dict[str, float]], removed: int) -> dict[str, dict[str, float]]:
    """Set ``removed`` to the pool sentences the filter drops: the test texts stay the same."""
    return {metric: {**values, "removed": removed} for metric, values in result.items()}
