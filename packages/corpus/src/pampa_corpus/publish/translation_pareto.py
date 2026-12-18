"""The Pareto frontiers of the translation benchmark: quality against model size, on the same sentences.

The benchmark (``benchmarks/translation/`` on the Hub) scores 17 models with chrF++, COMET-22 and
MetricX-24. Its card averages each model over its own rows. Here every model is compared on the same
sentences, without the rows known to be wrong:

* the six languages NLLB was given a source code it does not know for (issue #464),
* the ``qwen3.8-27b`` rows generated with thinking on, prompt version 3 (#465),
* the Tatoeba rows stored twice (#466).

Only the sentences every model kept are scored. A model's score is the mean over its languages of its mean
per language, so each language counts once. A size is every parameter the checkpoint stores, as the Hub counts
them (``safetensors.total``). NLLB-200 3.3B stores no safetensors, so its size is the 3.3B of its model card.
"""

from importlib.resources import files
from pathlib import Path

import polars as pl

SCORES = "benchmarks/translation/scores"
FIGURE = "benchmarks/translation/plots/pareto.png"
MODELS = files("pampa_corpus").joinpath("publish/assets/translation_models.csv")
WRONG_NLLB_CODES = ("cmn_Hani", "yue_Hani", "ekk_Latn", "fas_Arab", "srp_Latn", "fry_Latn")
THINKING_MODEL, THINKING_VERSION = "qwen3.8-27b", "3"
KEY = ("benchmark", "corpus_lang", "segment_id")
METRICS = {"chrf_pp": True, "comet22": True, "metricx24": False}  # metric: higher is better
COLUMNS = ("prompt_version", *KEY, *METRICS)


def read_models() -> pl.DataFrame:
    """Every model: ``model`` (its Hub folder), ``hub_id``, ``label`` (its name) and ``parameters``."""
    return pl.read_csv(MODELS.read_bytes())


def read_scores(folder: Path) -> pl.LazyFrame:
    """Every score row under ``folder`` (``<model>/<benchmark>/<shard>.parquet``), named by its model folder.

    A shard written with no rows has no columns, so it is skipped.
    """
    frames = [
        pl.scan_parquet(path).select(COLUMNS).with_columns(model=pl.lit(path.parent.parent.name))
        for path in sorted(folder.glob("*/*/*.parquet"))
        if pl.read_parquet_schema(path)
    ]
    return pl.concat(frames)


def clean(scores: pl.LazyFrame) -> pl.LazyFrame:
    """The rows every model shares, without the known-wrong ones, each row once."""
    kept = scores.filter(
        ~pl.col("corpus_lang").is_in(WRONG_NLLB_CODES),
        ~((pl.col("model") == THINKING_MODEL) & (pl.col("prompt_version") == THINKING_VERSION)),
    ).unique(subset=["model", *KEY], keep="first", maintain_order=True)
    models = pl.col("model").n_unique()
    common = (
        kept.group_by(KEY).agg(models.alias("n")).filter(pl.col("n") == kept.select(models).collect().item())
    )
    return kept.join(common.select(KEY), on=KEY)


def points(clean: pl.LazyFrame, models: pl.DataFrame) -> pl.DataFrame:
    """One row per model: its size and its mean score per metric over languages, smallest model first."""
    per_language = clean.group_by("model", "corpus_lang").agg(pl.col(list(METRICS)).mean())
    scores = per_language.group_by("model").agg(pl.col(list(METRICS)).mean()).collect()
    unsized = sorted(set(scores["model"]) - set(models["model"]))
    if unsized:
        raise ValueError(f"models without a size: {', '.join(unsized)}")
    return scores.join(models.select("model", "label", "parameters"), on="model").sort("parameters", "model")


def frontier(points: pl.DataFrame, metric: str) -> pl.DataFrame:
    """The models no smaller or equal one matches on ``metric``, smallest first."""
    higher = METRICS[metric]
    ordered = points.sort("parameters", metric, "model", descending=[False, higher, False])
    value = pl.col(metric) if higher else -pl.col(metric)
    best = value.cum_max().shift(1, fill_value=float("-inf"))
    return ordered.filter(value > best)
