"""The labelling rounds published with the corpus, and the relevant flag of a corpus row.

A round is named from its model slug and its prompt hash, e.g. ``lfm25-dspark-p2fb4856`` (its configuration
is in ``labels/rounds.json``, under that name), and lives in ``labels/<alias>/`` of the dataset, its model's
alias (``pampa_common.layout.MODEL_ALIASES``).

A release before v2.0 carries ``landuse`` inline. From v2.0 the labels live in the current round's sidecar,
so the flag is the round's ``yes`` decision, joined on id: ``corpus`` reads either.
"""

from pathlib import Path

import polars as pl

from pampa_corpus.label import prompt


def _round(slug: str) -> str:
    return f"{slug}-p{prompt.PROMPT_SHA256[:7]}"


CURRENT = _round("lfm25-dspark")  # LFM2.5-2.6B with its DSpark draft: the round ``landuse`` reads
GEMMA = _round("gemma4-e4b")  # Gemma 4 E4B-it, the second round
ALIASES = {CURRENT: "lfm25", GEMMA: "gemma4"}


def folder(round_name: str) -> str:
    """The round's folder in the dataset, e.g. ``labels/lfm25``."""
    return f"labels/{ALIASES[round_name]}"


def _decisions(release: Path, round_name: str) -> pl.LazyFrame:
    return pl.scan_parquet(release / folder(round_name) / "decisions.parquet")


def corpus(release: Path) -> pl.LazyFrame:
    """The rows (``data/``) of the release downloaded in ``release``, with LFM2.5's booleans.

    ``landuse``: LFM2.5 said yes; ``lfm_failed``: it gave no usable answer. With the Gemma round in the
    release, ``gemma`` holds its decision: ``yes``, ``no`` or ``failed``.
    """
    data = pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet")
    if "landuse" not in data.collect_schema().names():
        decision = pl.col("decision")
        labels = _decisions(release, CURRENT).select(
            "id", landuse=decision == "yes", lfm_failed=~decision.is_in(["yes", "no"])
        )
        data = data.join(labels, on="id", how="left")
    if (release / folder(GEMMA) / "decisions.parquet").is_file():
        data = data.join(_decisions(release, GEMMA).select("id", gemma="decision"), on="id", how="left")
    return data
