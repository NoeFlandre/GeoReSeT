"""Score the evaluation without each filter's sentences, against size-matched controls.

A filter flags sentences (``filters``). Taking them out changes two things at once:
which sentences remain, and how many and of what kind. To isolate the first, each
filter is compared with two controls that drop the same number of sentences:

- **random:** that many sentences, drawn at random;
- **matched:** the same count in every stratum (the sentence's source and its gold
  classes at level 1) as the filter, so the source and class mix stay the filter's.

Every arm is a subset of the same scored sample, so the model, prompt, seed and
answers are identical. The **effect** of a filter is its F1 minus the mean F1 of
its matched controls; the **change** is its F1 minus the unfiltered F1. Both get a
95% paired bootstrap interval: each resample of the texts is applied to the arms
being compared together, and to a different control draw each time. The p-value
is two-sided, from the same resamples of the effect, and ``p_holm`` corrects it
for the number of filters (Holm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from georeset_corpus_assessment.filters import FILTERS
from georeset_corpus_assessment.metrics import (
    BATCH_CELLS,
    CONFIDENCE,
    RESAMPLES,
    label_counts,
    resample_weights,
    weighted_f1,
)
from georeset_corpus_assessment.scoring import label_sets
from georeset_corpus_assessment.settings import SEED

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray

    from georeset_corpus_assessment.legend import Legend

# Flagged sentences kept per filter and source, for a reader to check what a filter catches.
EXAMPLES_PER_SOURCE = 50
# Control draws per filter when every draw reuses the same answers (a rescoring).
DRAWS = 1000
METRICS = ("micro_f1", "macro_f1")
# Resample weights held in memory at once (resamples x texts).
ABLATION_SCHEMA = {
    "filter": pl.String,
    "level": pl.Int64,
    "metric": pl.String,
    "sentences": pl.Int64,
    "removed": pl.Int64,
    "unfiltered": pl.Float64,
    "filtered": pl.Float64,
    "random": pl.Float64,
    "matched": pl.Float64,
    "change": pl.Float64,
    "change_low": pl.Float64,
    "change_high": pl.Float64,
    "vs_random": pl.Float64,
    "effect": pl.Float64,
    "effect_low": pl.Float64,
    "effect_high": pl.Float64,
    "p_value": pl.Float64,
    "p_holm": pl.Float64,
}

_RECORD_SCHEMA = {name: dtype for name, dtype in ABLATION_SCHEMA.items() if name != "p_holm"}


@dataclass(frozen=True)
class Arm:
    """Answers scored on subsets of the same texts.

    ``counts`` comes from ``label_counts`` (texts, 3, labels); each row of ``keep``
    (draws, texts) is one subset, True for the texts it scores.
    """

    counts: NDArray[np.float32]
    keep: NDArray[np.bool_]


def strata(sources: Sequence[str], gold: Sequence[frozenset[str]], legend: Legend) -> NDArray[np.int64]:
    """Return a code per text for its source and its gold classes at level 1."""
    keys = [
        f"{source}|{','.join(sorted(legend.roll_up(truth, 1)))}"
        for source, truth in zip(sources, gold, strict=True)
    ]
    _, codes = np.unique(np.asarray(keys), return_inverse=True)
    return codes.astype(np.int64)


def control_keeps(
    groups: NDArray[np.int64], drop: NDArray[np.bool_], draws: int, seed: int
) -> NDArray[np.bool_]:
    """Return ``draws`` subsets that each drop, in every group, as many texts as ``drop`` does.

    Within a group the dropped texts are drawn at random; with one group for all texts
    this is a plain random drop of the same size.
    """
    rng = np.random.default_rng(seed)
    wanted = np.bincount(groups[drop], minlength=groups.max() + 1)
    keeps = np.empty((draws, groups.size), dtype=bool)
    for draw in range(draws):
        order = np.lexsort((rng.random(groups.size), groups))
        starts = np.searchsorted(groups[order], np.arange(wanted.size))
        rank = np.empty(groups.size, dtype=np.int64)
        rank[order] = np.arange(groups.size) - starts[groups[order]]
        keeps[draw] = rank >= wanted[groups]
    return keeps


def holm(p_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return Holm's step-down adjustment of ``p_values``, each capped at 1."""
    order = np.argsort(p_values, kind="stable")
    scaled = p_values[order] * (p_values.size - np.arange(p_values.size))
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def contrast(
    *,
    filtered: Arm,
    unfiltered: Arm,
    random: Sequence[Arm],
    matched: Sequence[Arm],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Compare a filter's arm with the unfiltered arm and the controls, per metric.

    Every arm scores the same texts; ``filtered`` and ``unfiltered`` hold one subset
    each, and the controls one or more draws each.
    """
    point = {
        "unfiltered": _score(unfiltered)[0],
        "filtered": _score(filtered)[0],
        "random": np.concatenate([_score(arm) for arm in random]).mean(axis=0),
        "matched": np.concatenate([_score(arm) for arm in matched]).mean(axis=0),
    }
    change, effect = _paired_differences(filtered, unfiltered, matched, resamples, seed)
    tail = (1 - CONFIDENCE) / 2
    floor = 1 / resamples
    p_values = np.maximum(2 * np.minimum((effect <= 0).mean(axis=0), (effect >= 0).mean(axis=0)), floor)
    removed = int(unfiltered.keep[0].sum() - filtered.keep[0].sum())
    result = {}
    for column, metric in enumerate(METRICS):
        values = {name: float(score[column]) for name, score in point.items()}
        change_low, change_high = np.quantile(change[:, column], [tail, 1 - tail])
        effect_low, effect_high = np.quantile(effect[:, column], [tail, 1 - tail])
        result[metric] = {
            "sentences": int(unfiltered.keep[0].sum()),
            "removed": removed,
            **values,
            "change": values["filtered"] - values["unfiltered"],
            "change_low": float(change_low),
            "change_high": float(change_high),
            "vs_random": values["filtered"] - values["random"],
            "effect": values["filtered"] - values["matched"],
            "effect_low": float(effect_low),
            "effect_high": float(effect_high),
            "p_value": float(min(p_values[column], 1.0)),
        }
    return result


def _score(arm: Arm) -> NDArray[np.float64]:
    return weighted_f1(arm.counts, arm.keep.astype(np.float32))


def _paired_differences(
    filtered: Arm, unfiltered: Arm, matched: Sequence[Arm], resamples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return, per resample, filtered minus unfiltered and filtered minus one matched draw.

    Resample ``b`` is paired with matched draw ``b`` (cycling over all the arms' draws).
    """
    rng = np.random.default_rng(seed)
    texts = filtered.keep.shape[1]
    batch = max(1, BATCH_CELLS // texts)
    owners = np.concatenate([np.full(arm.keep.shape[0], index) for index, arm in enumerate(matched)])
    rows = np.concatenate([np.arange(arm.keep.shape[0]) for arm in matched])
    changes, effects = [], []
    for start in range(0, resamples, batch):
        size = min(batch, resamples - start)
        weights = resample_weights(rng, size, texts)
        own = weighted_f1(filtered.counts, weights * filtered.keep[0])
        changes.append(own - weighted_f1(unfiltered.counts, weights * unfiltered.keep[0]))
        draw = (start + np.arange(size)) % owners.size
        controls = np.empty_like(own)
        for index, arm in enumerate(matched):
            mine = np.flatnonzero(owners[draw] == index)
            controls[mine] = weighted_f1(arm.counts, weights[mine] * arm.keep[rows[draw[mine]]])
        effects.append(own - controls)
    return np.concatenate(changes), np.concatenate(effects)


def rescore(
    answers: pl.DataFrame,
    flags: pl.DataFrame,
    legend: Legend,
    *,
    names: Iterable[str] = FILTERS,
    draws: int = DRAWS,
    resamples: int = RESAMPLES,
) -> pl.DataFrame:
    """Score published ``answers`` without each filter's sentences, at every level.

    ``answers`` holds ``id``, ``gold_identifiers`` and ``predicted``; ``flags`` holds
    ``id``, ``source`` and one boolean column per name in ``names`` (by default the
    output of ``filters.corpus_flags``). Answers without flags are left out of every arm.
    """
    rows, counts, groups = flagged_answers(answers, flags, legend)
    records = [
        record
        for name in names
        for record in flatten(
            {"filter": name},
            _rescore_filter(counts, rows[name].to_numpy(), groups, draws, resamples),
        )
    ]
    return with_holm(pl.DataFrame(records, schema=_RECORD_SCHEMA), ["level", "metric"])


def flagged_answers(
    answers: pl.DataFrame, flags: pl.DataFrame, legend: Legend
) -> tuple[pl.DataFrame, dict[int, NDArray[np.float32]], NDArray[np.int64]]:
    """Return the answers that have flags, joined with them, their label counts per level and their strata."""
    rows = answers.join(flags, on="id", how="inner", maintain_order="left")
    gold = label_sets(rows["gold_identifiers"])
    return (
        rows,
        level_counts(gold, label_sets(rows["predicted"]), legend),
        strata(rows["source"].to_list(), gold, legend),
    )


def _rescore_filter(
    counts: dict[int, NDArray[np.float32]],
    drop: NDArray[np.bool_],
    groups: NDArray[np.int64],
    draws: int,
    resamples: int,
) -> dict[int, dict[str, dict[str, float]]]:
    """Return one filter's comparison at every level, its controls drawn once for all levels."""
    everything = np.ones((1, drop.size), dtype=bool)
    random_keeps = control_keeps(np.zeros(drop.size, dtype=np.int64), drop, draws, SEED)
    matched_keeps = control_keeps(groups, drop, draws, SEED)
    return {
        level: contrast(
            filtered=Arm(at_level, ~drop[None]),
            unfiltered=Arm(at_level, everything),
            random=[Arm(at_level, random_keeps)],
            matched=[Arm(at_level, matched_keeps)],
            resamples=resamples,
        )
        for level, at_level in counts.items()
    }


def level_counts(
    gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]], legend: Legend
) -> dict[int, NDArray[np.float32]]:
    """Return the label counts (see ``label_counts``) at every level of ``legend``."""
    return {
        level: label_counts(
            [legend.roll_up(truth, level) for truth in gold],
            [legend.roll_up(guess, level) for guess in predicted],
        )
        for level in legend.levels
    }


def flatten(
    key: Mapping[str, object], by_level: dict[int, dict[str, dict[str, float]]]
) -> list[dict[str, object]]:
    """Return one record per level and metric of a comparison, each starting with ``key``."""
    return [
        {**key, "level": level, "metric": metric, **values}
        for level, by_metric in by_level.items()
        for metric, values in by_metric.items()
    ]


def with_holm(table: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Add ``p_holm``: each ``p_value`` corrected over the rows that share ``by``."""
    keys = table.select(by).rows()
    p_values = table["p_value"].to_numpy()
    adjusted = np.empty_like(p_values)
    for key in set(keys):
        rows = [row for row, other in enumerate(keys) if other == key]
        adjusted[rows] = holm(p_values[rows])
    return table.with_columns(p_holm=pl.Series(adjusted))


def removed_by_source(flags: pl.DataFrame) -> pl.DataFrame:
    """Return, per filter and source, the sentences and how many the filter flags."""
    return pl.concat(
        flags.group_by("source", maintain_order=True)
        .agg(pl.len().cast(pl.Int64).alias("sentences"), pl.col(name).sum().cast(pl.Int64).alias("removed"))
        .select(pl.lit(name).alias("filter"), "source", "sentences", "removed")
        for name in FILTERS
    )


def examples(
    sample: pl.DataFrame, flags: pl.DataFrame, per_source: int = EXAMPLES_PER_SOURCE
) -> pl.DataFrame:
    """Return up to ``per_source`` flagged sentences of ``sample`` per filter and source, seeded."""
    rows = sample.select("id", "text").join(flags, on="id", how="inner", maintain_order="left")
    shuffled = rows.with_columns(_key=pl.col("id").hash(SEED)).sort("_key")
    return pl.concat(
        shuffled.filter(pl.col(name))
        .group_by("source", maintain_order=True)
        .head(per_source)
        .select(pl.lit(name).alias("filter"), "source", "id", "text")
        for name in FILTERS
    )
