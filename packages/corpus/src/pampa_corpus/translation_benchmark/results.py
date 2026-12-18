"""The benchmark's results: every model on the same sentences, each language counted once.

A model's score on a metric is the mean over languages of its mean per language, on the segments every
model translated. Averaging over each model's own rows instead (as the first card did, #467) mixes test
sets: Tatoeba alone holds 64% of the segments, and a model missing a language is compared on other text.
NLLB does not know West Frisian (``fry_Latn``), so no model is scored on it here.

COMET-22 and MetricX-24 exist only for the languages their models know (``config``: ``neural``), so a model's
neural scores average those languages.
"""

from pathlib import Path

import polars as pl

from pampa_corpus.translation_benchmark.config import NLLB
from pampa_corpus.translation_benchmark.score import FLAGS

KEY = ("benchmark", "corpus_lang", "segment_id")
METRICS = {"chrf_pp": True, "comet22": True, "metricx24": False}  # metric: higher is better
COLUMNS = (*KEY, *METRICS, *FLAGS)


def read_scores(folder: Path, columns: tuple[str, ...] | None = COLUMNS) -> pl.LazyFrame:
    """The score rows under ``folder`` (``<model>/...``), named by their model's folder (``columns``, or all).

    A file written with no rows has no columns, so it is skipped.
    """
    frames = [
        pl.scan_parquet(path)
        .select(columns or pl.all())
        .with_columns(model=pl.lit(path.relative_to(folder).parts[0]))
        for path in sorted(folder.rglob("*.parquet"))
        if pl.read_parquet_schema(path)
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def common(scores: pl.LazyFrame) -> pl.LazyFrame:
    """The rows of the segments every model translated. A segment scored twice for a model is refused."""
    twice = scores.group_by("model", *KEY).len().filter(pl.col("len") > 1).collect()
    if len(twice):
        raise ValueError(f"{len(twice)} segments scored more than once, first: {twice.row(0)}")
    models = scores.select(pl.col("model").n_unique()).collect().item()
    shared = scores.group_by(KEY).agg(pl.len().alias("models")).filter(pl.col("models") == models)
    return scores.join(shared.select(KEY), on=KEY)


def per_language(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Each model's mean per language: the metrics, and the share of segments failing any check."""
    failed = pl.any_horizontal(FLAGS).mean().alias("failures")
    return rows.group_by("model", "corpus_lang").agg(pl.col(list(METRICS)).mean(), failed)


def points(rows: pl.LazyFrame, models: pl.DataFrame) -> pl.DataFrame:
    """One row per model, smallest first: its size, its macro scores and the languages where it is best.

    ``best_languages``: the languages where no model has a higher chrF++.
    """
    languages = per_language(rows).collect()
    best = languages.filter(pl.col("chrf_pp") == pl.col("chrf_pp").max().over("corpus_lang"))
    scores = (
        languages.group_by("model")
        .agg(pl.col(*METRICS, "failures").mean(), pl.len().alias("languages"))
        .join(best.group_by("model").len("best_languages"), on="model", how="left")
        .with_columns(pl.col("best_languages").fill_null(0))
    )
    unsized = sorted(set(scores["model"]) - set(models["model"]))
    if unsized:
        raise ValueError(f"models without a size: {', '.join(unsized)}")
    return scores.join(models.select("model", "label", "parameters"), on="model").sort("parameters", "model")


def by_testset(rows: pl.LazyFrame) -> pl.DataFrame:
    """Each model's chrF++ on each test set, macro over the test set's languages: one column per test set."""
    means = rows.group_by("model", "benchmark", "corpus_lang").agg(pl.col("chrf_pp").mean())
    table = means.group_by("model", "benchmark").agg(pl.col("chrf_pp").mean()).collect()
    return table.pivot("benchmark", index="model", values="chrf_pp", sort_columns=True).sort("model")


def frontier(points: pl.DataFrame, metric: str) -> pl.DataFrame:
    """The models no smaller or equal one matches on ``metric``, smallest first."""
    higher = METRICS[metric]
    ordered = points.sort("parameters", metric, "model", descending=[False, higher, False])
    value = pl.col(metric) if higher else -pl.col(metric)
    return ordered.filter(value > value.cum_max().shift(1, fill_value=float("-inf")))


def nllb_rank(points: pl.DataFrame, metric: str) -> int:
    """NLLB's place among the models on ``metric``, 1 for the best."""
    ranked = points.sort(metric, descending=METRICS[metric])["model"].to_list()
    return ranked.index(NLLB) + 1
