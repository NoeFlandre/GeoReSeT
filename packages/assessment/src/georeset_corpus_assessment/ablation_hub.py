"""Runs of the noise-filter audit: corpus reads, per-pool tables and Hub commits.

The logic is unit-tested in ``filters``, ``ablation``, ``ablation_knn`` and
``ablation_card``; these functions are I/O. ``ablate-filters`` runs on any machine
with about 16 GB of memory, ``ablate-knn`` on a GPU node of Grid'5000.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from georeset_common.log import say

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.ablation import examples, removed_by_source, rescore
from georeset_corpus_assessment.ablation_card import EXAMPLES, REMOVED, RESCORED
from georeset_corpus_assessment.comparison import best_k
from georeset_corpus_assessment.filters import corpus_flags
from georeset_corpus_assessment.layout import KNN_DIR, LLM_PREDICTIONS, METRICS, PREDICTIONS

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

# The pools are English sentences as written, so the English partitions are the corpus they come from.
ENGLISH = "data/*/eng_Latn/*.parquet"
CORPUS_COLUMNS = ["id", "text", "source", "osm_tag", "polygon_ids"]
KNN_METRICS = f"{KNN_DIR}/{METRICS}"
# The published files of a sentence pool that the rescoring reads.
RESCORE_INPUTS = ("summary.json", LLM_PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}", KNN_METRICS)
ANSWERS = ["id", "gold_identifiers", "predicted"]


def read_flags() -> pl.DataFrame:  # pragma: no cover
    """Flag every single-polygon English sentence of the pinned corpus, from one download."""
    folder = hub.snapshot(
        settings.SOURCE_DATASET,
        [ENGLISH, *settings.LABELLING_ROUNDS.values()],
        revision=settings.SOURCE_DATASET_REVISION,
        max_workers=4,
    )
    corpus = pl.scan_parquet(folder / ENGLISH).select(CORPUS_COLUMNS)
    lfm, gemma = (
        pl.scan_parquet(folder / path).select("id", "decision") for path in settings.LABELLING_ROUNDS.values()
    )
    return corpus_flags(corpus, lfm, gemma).collect(engine="streaming")


def rescore_pool(
    folder: Path, name: str, flags: pl.DataFrame, legend: Legend
) -> list[Path]:  # pragma: no cover
    """Write a published pool's rescoring, flagged counts and examples into its ``analyses/filters/``."""
    model = pl.read_parquet(folder / LLM_PREDICTIONS, columns=[*ANSWERS, "text"])
    tables = [rescore(model, flags, legend).select(pl.lit("model").alias("method"), pl.all())]
    if (folder / KNN_DIR / PREDICTIONS).exists():
        k = best_k(pl.read_parquet(folder / KNN_METRICS))
        knn = pl.read_parquet(folder / KNN_DIR / PREDICTIONS).filter(pl.col("k") == k).select(ANSWERS)
        tables.append(rescore(knn, flags, legend).select(pl.lit("knn").alias("method"), pl.all()))
    sample = flags.join(model.select("id"), on="id", how="semi")
    outputs = {
        RESCORED: pl.concat(tables),
        REMOVED: removed_by_source(sample),
        EXAMPLES: examples(model, flags),
    }
    written = []
    for path, table in outputs.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        table.select(pl.lit(name).alias("pool"), pl.all()).write_parquet(folder / path)
        written.append(folder / path)
    say(f"{name}: {model.height:,} answers, {sample.height:,} with flags")
    return written
