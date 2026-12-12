"""The photo evals scored on the flags of the photos dataset: 360° photos, and each location flag.

The published photo answers (the LLM's, and kNN's at ``KNN_K``) are scored again on
subsets picked by the ``flags`` table of the photos dataset. Nothing is answered again.

- **360° and flat:** on the Mapillary photos only, F1 of the photos flagged ``is_360``
  against the flat ones, three ways (``COMPARISONS``):

  - ``raw``: every 360° photo against every flat one;
  - ``class_mix``: flat photos weighted so that their mix of level-1 gold classes is
    the 360° photos' mix;
  - ``same_cells``: only the H3 cells of the sample that hold both kinds, each flat
    photo weighted so that a cell's flat photos weigh as much as its 360° photos.

  Each group is resampled on its own (bootstrap); the gap's interval is that of the
  360° draw minus the flat draw.
- **Location flags:** each flag's photos dropped, against as many photos dropped at
  random or in the same strata (platform and level-1 gold classes), with
  ``ablation.rescore``; and the flagged photos on their own against as many unflagged
  photos per stratum (``alone``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import polars.selectors as cs

from georeset_corpus_assessment.ablation import (
    DRAWS,
    METRICS,
    flagged_answers,
    flatten,
    level_counts,
    rescore,
)
from georeset_corpus_assessment.metrics import (
    BATCH_CELLS,
    CONFIDENCE,
    RESAMPLES,
    resample_weights,
    weighted_f1,
)
from georeset_corpus_assessment.scoring import label_sets
from georeset_corpus_assessment.settings import SEED

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from georeset_corpus_assessment.legend import Legend

# The location flags of the photos dataset's ``flags`` table, in the order its card lists them (and ours).
LOCATION_FLAGS = (
    "bad_location",
    "coarse_location",
    "stacked_location",
    "at_sea",
    "aircraft_view",
    "not_photo",
    "bad_timestamp",
)
SHAPE = "is_360"
# The only platform with 360° photos.
SHAPE_PLATFORM = "mapillary"
COMPARISONS = ("raw", "class_mix", "same_cells")
# The kNN answers scored: one k, the one every photo card quotes.
KNN_K = 10
METHODS = ("llm", "knn")
_TAIL = (1 - CONFIDENCE) / 2


def photo_flags(flags: pl.DataFrame) -> pl.DataFrame:
    """Return the photos dataset's ``flags`` keyed as the Assessment keys photos (``platform/photo_id``).

    ``source`` is the platform, the stratum ``ablation.rescore`` matches its controls on.
    """
    return flags.select(
        (pl.col("platform") + "/" + pl.col("photo_id")).alias("id"),
        pl.col("platform").alias("source"),
        *(pl.col(name).fill_null(value=False) for name in (*LOCATION_FLAGS, SHAPE)),
    )


def shape_weights(is_360: pl.Series, classes: pl.Series, cells: pl.Series) -> dict[str, NDArray[np.float64]]:
    """Return, per comparison, each photo's weight; 0 leaves it out.

    ``classes`` is each photo's level-1 gold classes as one key, ``cells`` its H3 cell.
    """
    shape = pl.col("shape")
    flat = ~shape
    in_cell_360, in_cell_flat = shape.sum().over("cell"), flat.sum().over("cell")
    share_360 = shape.sum().over("key") / shape.sum()
    share_flat = flat.sum().over("key") / flat.sum()
    frame = pl.DataFrame({"shape": is_360, "key": classes, "cell": cells}).select(
        raw=pl.lit(1.0),
        class_mix=pl.when(shape).then(1.0).otherwise(share_360 / share_flat),
        same_cells=pl.when((in_cell_360 > 0) & (in_cell_flat > 0))
        .then(pl.when(shape).then(1.0).otherwise(in_cell_360 / in_cell_flat))
        .otherwise(0.0),
    )
    return {name: frame[name].to_numpy() for name in COMPARISONS}


def _resampled(
    counts: NDArray[np.float32], base: NDArray[np.float64], rng: np.random.Generator, resamples: int
) -> NDArray[np.float64]:
    """Return the micro and macro F1 of ``resamples`` bootstrap draws of weighted texts, (resamples, 2)."""
    batch = max(1, BATCH_CELLS // counts.shape[0])
    sizes = [min(batch, resamples - start) for start in range(0, resamples, batch)]
    return np.concatenate(
        [
            weighted_f1(counts, (resample_weights(rng, size, counts.shape[0]) * base).astype(np.float32))
            for size in sizes
        ]
    )


def gap(
    counts: NDArray[np.float32],
    is_360: NDArray[np.bool_],
    weights: NDArray[np.float64],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Return, per metric, the weighted F1 of the 360° and the flat photos and their gap (360° - flat)."""
    rng = np.random.default_rng(seed)
    points, draws = [], []
    for group in (is_360 & (weights > 0), ~is_360 & (weights > 0)):
        base = weights[group]
        points.append(weighted_f1(counts[group], base[None].astype(np.float32))[0])
        draws.append(_resampled(counts[group], base, rng, resamples))
    differences = draws[0] - draws[1]
    return {
        metric: {
            "f1_360": float(points[0][column]),
            "f1_flat": float(points[1][column]),
            "gap": float(points[0][column] - points[1][column]),
            "gap_low": float(np.quantile(differences[:, column], _TAIL)),
            "gap_high": float(np.quantile(differences[:, column], 1 - _TAIL)),
        }
        for column, metric in enumerate(METRICS)
    }


def shape_gaps(rows: pl.DataFrame, legend: Legend, *, resamples: int = RESAMPLES) -> pl.DataFrame:
    """Return the 360° against flat comparisons of ``rows``, at every level and metric.

    ``rows`` holds ``gold_identifiers``, ``predicted``, ``cell`` and ``is_360``. A
    comparison that keeps no photo of one kind is left out.
    """
    gold = label_sets(rows["gold_identifiers"])
    counts = level_counts(gold, label_sets(rows["predicted"]), legend)
    classes = pl.Series([",".join(sorted(legend.roll_up(truth, 1))) for truth in gold])
    records = [
        record
        for comparison, weights in shape_weights(rows[SHAPE], classes, rows["cell"]).items()
        for record in _comparison(comparison, weights, rows, counts, resamples)
    ]
    return pl.DataFrame(records, schema=SHAPE_SCHEMA)


def _comparison(
    comparison: str,
    weights: NDArray[np.float64],
    rows: pl.DataFrame,
    counts: dict[int, NDArray[np.float32]],
    resamples: int,
) -> list[dict[str, object]]:
    """Return one comparison's records at every level and metric; none when it keeps no photo of one kind."""
    is_360, kept = rows[SHAPE].to_numpy(), weights > 0
    sizes = {"photos_360": int((is_360 & kept).sum()), "photos_flat": int((~is_360 & kept).sum())}
    if min(sizes.values()) == 0:
        return []
    cells = rows.filter(pl.Series(kept))["cell"].n_unique() if comparison == "same_cells" else None
    by_level = {
        level: gap(at_level, is_360, weights, resamples=resamples) for level, at_level in counts.items()
    }
    return flatten({"comparison": comparison, **sizes, "cells": cells}, by_level)


SHAPE_SCHEMA = {
    "comparison": pl.String,
    "photos_360": pl.Int64,
    "photos_flat": pl.Int64,
    "cells": pl.Int64,
    "level": pl.Int64,
    "metric": pl.String,
    "f1_360": pl.Float64,
    "f1_flat": pl.Float64,
    "gap": pl.Float64,
    "gap_low": pl.Float64,
    "gap_high": pl.Float64,
}


def matched_picks(
    groups: NDArray[np.int64], chosen: NDArray[np.bool_], draws: int, seed: int
) -> NDArray[np.bool_]:
    """Return ``draws`` subsets of the rows not ``chosen``: in each group, as many as ``chosen`` holds.

    A group with fewer such rows gives all of them.
    """
    rng = np.random.default_rng(seed)
    wanted = np.bincount(groups[chosen], minlength=groups.max() + 1)
    picks = np.empty((draws, groups.size), dtype=bool)
    for draw in range(draws):
        # The candidates (not chosen) come first in their group, in random order.
        order = np.lexsort((rng.random(groups.size), chosen, groups))
        starts = np.searchsorted(groups[order], np.arange(wanted.size))
        rank = np.empty(groups.size, dtype=np.int64)
        rank[order] = np.arange(groups.size) - starts[groups[order]]
        picks[draw] = (rank < wanted[groups]) & ~chosen
    return picks


def alone(
    counts: NDArray[np.float32],
    chosen: NDArray[np.bool_],
    groups: NDArray[np.int64],
    *,
    draws: int = DRAWS,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Return, per metric, the F1 of the ``chosen`` texts against matched unchosen texts, and the gap.

    The unchosen side is the mean over ``draws`` matched subsets (``matched_picks``).
    Resample ``b`` resamples the chosen texts and matched subset ``b`` (cycling), each
    on its own.
    """
    picks = matched_picks(groups, chosen, draws, seed)
    flagged = weighted_f1(counts, chosen[None].astype(np.float32))[0]
    unflagged = weighted_f1(counts, picks.astype(np.float32)).mean(axis=0)
    rng = np.random.default_rng(seed)
    own = _resampled(counts[chosen], np.ones(int(chosen.sum())), rng, resamples)
    rows = [np.flatnonzero(picks[draw % draws]) for draw in range(resamples)]
    texts = counts.shape[0]
    batch = max(1, BATCH_CELLS // texts)
    others = []
    for start in range(0, resamples, batch):
        weights = np.zeros((min(batch, resamples - start), texts), dtype=np.float32)
        for offset, kept in enumerate(rows[start : start + weights.shape[0]]):
            weights[offset] = np.bincount(kept[rng.integers(0, kept.size, kept.size)], minlength=texts)
        others.append(weighted_f1(counts, weights))
    differences = own - np.concatenate(others)
    return {
        metric: {
            "flagged": int(chosen.sum()),
            "f1_flagged": float(flagged[column]),
            "f1_unflagged": float(unflagged[column]),
            "gap": float(flagged[column] - unflagged[column]),
            "gap_low": float(np.quantile(differences[:, column], _TAIL)),
            "gap_high": float(np.quantile(differences[:, column], 1 - _TAIL)),
        }
        for column, metric in enumerate(METRICS)
    }


ALONE_SCHEMA = {
    "flag": pl.String,
    "level": pl.Int64,
    "metric": pl.String,
    "flagged": pl.Int64,
    "f1_flagged": pl.Float64,
    "f1_unflagged": pl.Float64,
    "gap": pl.Float64,
    "gap_low": pl.Float64,
    "gap_high": pl.Float64,
}


def flagged_alone(
    answers: pl.DataFrame,
    flags: pl.DataFrame,
    legend: Legend,
    *,
    draws: int = DRAWS,
    resamples: int = RESAMPLES,
) -> pl.DataFrame:
    """Return each location flag's photos against matched unflagged photos, at every level and metric.

    ``flags`` comes from ``photo_flags``; answers without flags are left out, and so is
    a flag that marks none of the answers.
    """
    rows, counts, groups = flagged_answers(answers, flags, legend)
    records = [
        record
        for name in LOCATION_FLAGS
        if rows[name].any()
        for record in flatten(
            {"flag": name},
            {
                level: alone(at_level, rows[name].to_numpy(), groups, draws=draws, resamples=resamples)
                for level, at_level in counts.items()
            },
        )
    ]
    return pl.DataFrame(records, schema=ALONE_SCHEMA)


def score_pool(
    llm: pl.DataFrame,
    knn: pl.DataFrame,
    flags: pl.DataFrame,
    legend: Legend,
    *,
    draws: int = DRAWS,
    resamples: int = RESAMPLES,
) -> dict[str, pl.DataFrame]:
    """Return one photo pool's three tables, ``shape``, ``rescored`` and ``alone``, each with ``method``.

    ``llm`` holds the pool's ``predictions.parquet`` (with ``cell``), ``knn`` its
    ``knn/predictions.parquet``; ``flags`` comes from ``photo_flags``.
    """
    answers = {
        "llm": llm.select("id", "cell", "gold_identifiers", "predicted"),
        "knn": knn.filter(pl.col("k") == KNN_K)
        .select("id", "gold_identifiers", "predicted")
        .join(llm.select("id", "cell"), on="id", how="left", maintain_order="left"),
    }
    shapes = flags.filter(pl.col("source") == SHAPE_PLATFORM).select("id", SHAPE)
    tables: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
        "shape": lambda rows: shape_gaps(
            rows.join(shapes, on="id", how="inner", maintain_order="left"), legend, resamples=resamples
        ),
        "rescored": lambda rows: rescore(
            rows, flags, legend, names=LOCATION_FLAGS, draws=draws, resamples=resamples
        ).rename({"filter": "flag"}),
        "alone": lambda rows: flagged_alone(rows, flags, legend, draws=draws, resamples=resamples),
    }
    return {
        name: pl.concat(
            score(rows).select(pl.lit(method).alias("method"), pl.all()) for method, rows in answers.items()
        )
        for name, score in tables.items()
    }


def report(
    pools: dict[tuple[str, str], dict[str, pl.DataFrame]], llm_ids: pl.Series, flags: pl.DataFrame
) -> dict[str, object]:
    """Return every pool's tables as records, keyed by ``task`` and ``captioner``, and the 360° share.

    ``pools`` maps (task, captioner) to ``score_pool``'s tables; ``llm_ids`` holds the
    ids of every LLM sample, so the share counts each Mapillary photo once.
    """
    mapillary = flags.filter(pl.col("source") == SHAPE_PLATFORM, pl.col("id").is_in(llm_ids.implode()))
    tables = {
        name: pl.concat(
            tables[name].select(pl.lit(task).alias("task"), pl.lit(captioner).alias("captioner"), pl.all())
            for (task, captioner), tables in pools.items()
        )
        .with_columns(cs.float().round(6))
        .to_dicts()
        for name in ("shape", "rescored", "alone")
    }
    return {
        "knn_k": KNN_K,
        "mapillary_photos": mapillary.height,
        "mapillary_360": int(mapillary[SHAPE].sum()),
        **tables,
    }
