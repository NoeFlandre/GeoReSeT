"""E0 step 3: one English text vector per place, for each definition of a relevant sentence.

The four definitions (``DEFINITIONS``), one run each: the LFM2.5 round said ``yes`` (``lfm25``), the
Gemma round said ``yes`` (``gemma4``), both said ``yes`` (``both``), either said ``yes`` (``either``).

Under each, a place's sentences are its relevant English sentences, as in the places step
(``places.english_sentences``): written in English (``original``) or translated by NLLB (``nllb``),
from a document linked to this polygon only. Translations with any ``translation_flags`` are left
out. Exact duplicate English texts count once per place.

Each sentence takes the corpus' Harrier vector of its English text: ``embeddings/`` keyed by
``text_sha256`` for ``original``, ``embeddings_en/`` keyed by ``text_en_sha256`` for ``nllb``
(``VECTOR_FOLDERS``). A text with no vector in its folder takes the vector of the same text in the
other folder, if any. A place's vector is the mean of its sentences' vectors, re-normalised. A place
with no sentence under a definition is left out of that definition's table.

Some texts have no stored vector at all (the Gemma-only ``yes`` sentences, until
NoeFlandre/GeoReSeT-Corpus#130). By default that fails loudly, before anything is written: no place
silently loses a sentence. Given an encoder (the corpus' model with the Assessment's ``embedding``
settings), they are embedded instead, after ``embedding``'s canary has found the stored vectors again,
and the record says how many.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.alphaearth.places import (
    ENGLISH,
    ROUNDS,
    SENTENCE_COLUMNS,
    SENTENCES,
    english_sentences,
    relevant_ids,
)
from georeset_corpus_assessment.embedding import embed_missing
from georeset_corpus_assessment.knn import VECTOR_FOLDERS as KNN_VECTOR_FOLDERS
from georeset_corpus_assessment.knn import fill_by_text, text_keys
from georeset_corpus_assessment.pool import NLLB, ONE_POLYGON, ORIGINAL, landuse_ids
from georeset_corpus_assessment.prepare import DECISION_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from georeset_corpus_assessment.embedding import Encode

# Each round by the definition that uses it alone: ``lfm25``, ``gemma4``.
ROUND_OF = {name.split("-")[0]: name for name in ROUNDS}
BOTH, EITHER = "both", "either"
DEFINITIONS = (*ROUND_OF, BOTH, EITHER)
DIMENSIONS = 1024  # microsoft/harrier-oss-v1-0.6b
COLUMNS = ("polygon_id", "text", "n_sentences", "n_original", "n_translated")
SUMMARY_FILE = "text.json"
# Sentences per place, as the results are reported: the name of each bin and its bounds.
BINS = (("1", 1, 1), ("2-4", 2, 4), ("5-19", 5, 19), ("20+", 20, math.inf))

# Where the corpus keeps the vector of each kind of English text: folder and key column.
VECTOR_FOLDERS = {ORIGINAL: KNN_VECTOR_FOLDERS["original"], NLLB: KNN_VECTOR_FOLDERS["translated"]}
VECTOR_PATTERNS = [f"{folder}/*.parquet" for folder, _ in VECTOR_FOLDERS.values()]
TEXT_COLUMNS = [*SENTENCE_COLUMNS, "text", "text_en", "translation_flags"]
VECTOR = pl.Array(pl.Float32, DIMENSIONS)


def text_file(definition: str) -> str:
    """Return the name of the file that holds the place vectors under ``definition``."""
    return f"text_{definition}.parquet"


@dataclass(frozen=True)
class TextCorpus:
    """The sentences the text step reads (``TEXT_COLUMNS``) and the decisions by labelling round."""

    sentences: pl.DataFrame
    decisions: Mapping[str, pl.DataFrame]


@dataclass(frozen=True)
class Vectors:
    """One vector per distinct English text (``translation``, ``key``, ``vector``) and how they were found."""

    vectors: pl.DataFrame
    record: dict[str, Any]


@dataclass(frozen=True)
class TextRun:
    """The table of each definition run (``COLUMNS``, in the places' order) and the vectors' record."""

    tables: dict[str, pl.DataFrame]
    vectors: dict[str, Any]


def text_patterns(rounds: Iterable[str] = ROUNDS) -> list[str]:
    """Return the patterns of the corpus files ``read_texts`` reads: the sentences and the decisions."""
    return [SENTENCES, *(settings.LABELLING_ROUNDS[name] for name in rounds)]


def read_texts(folder: Path, polygon_ids: pl.Series, rounds: Iterable[str] = ROUNDS) -> TextCorpus:
    """Read the English single-polygon sentences of the places, and their decisions, from a local copy."""
    sentences = (
        pl.scan_parquet(folder / SENTENCES)
        .select(TEXT_COLUMNS)
        .filter(pl.col("translation").is_in(list(ENGLISH)) & ONE_POLYGON)
        .filter(pl.col("polygon_ids").list.first().is_in(polygon_ids.implode()))
        .collect()
    )
    decisions = {
        name: pl.scan_parquet(folder / settings.LABELLING_ROUNDS[name])
        .select(DECISION_COLUMNS)
        .join(sentences.lazy().select("id"), on="id", how="semi")
        .collect()
        for name in rounds
    }
    return TextCorpus(sentences, decisions)


def relevant(decisions: Mapping[str, pl.DataFrame], definition: str) -> pl.DataFrame:
    """Return the ids of the sentences relevant under ``definition``."""
    if definition == BOTH:
        lfm, gemma = (landuse_ids(decisions[name], "yes") for name in ROUND_OF.values())
        return lfm.join(gemma, on="id", how="semi").unique()
    names = ROUND_OF.values() if definition == EITHER else [ROUND_OF[definition]]
    return relevant_ids(decisions[name] for name in names)


def english_texts(sentences: pl.DataFrame, relevant: pl.DataFrame) -> pl.DataFrame:
    """Return the relevant unflagged English sentences of one polygon each, with their English text.

    Columns ``id``, ``polygon_id``, ``translation``, ``text`` (the corpus' ``text`` or, for ``nllb``,
    ``text_en``) and ``key``, the SHA-256 (hex) of that text, as the vectors are keyed.
    """
    english = pl.when(pl.col("translation") == ORIGINAL).then("text").otherwise("text_en")
    flagged = (pl.col("translation") == NLLB) & (pl.col("translation_flags").list.len() > 0)
    kept = (
        english_sentences(sentences, relevant)
        .join(sentences.select("id", "text", "text_en", "translation_flags"), on="id")
        .filter(~flagged.fill_null(value=False))
        .select("id", "polygon_id", "translation", english.alias("text"))
    )
    return kept.join(text_keys(kept), on="id")


def select_texts(corpus: TextCorpus, definitions: Iterable[str]) -> dict[str, pl.DataFrame]:
    """Return the English texts (``english_texts``) of each definition."""
    pool = english_texts(corpus.sentences, relevant(corpus.decisions, EITHER))
    return {name: pool.join(relevant(corpus.decisions, name), on="id", how="semi") for name in definitions}


def distinct_texts(selected: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """Return each distinct English text the definitions need: ``translation``, ``key``, ``text``."""
    return pl.concat(selected.values()).unique(["translation", "key"]).select("translation", "key", "text")


def read_stored(folder: Path, needed: pl.DataFrame) -> pl.DataFrame:
    """Return the stored vectors of the ``needed`` texts: ``translation``, ``key``, ``vector`` (float32)."""
    parts = [
        pl.scan_parquet(folder / name / "*.parquet")
        .select(pl.col(column).alias("key"), pl.col("vector").cast(VECTOR))
        .filter(pl.col("key").is_in(needed.filter(pl.col("translation") == kind)["key"].implode()))
        .select(pl.lit(kind).alias("translation"), "key", "vector")
        for kind, (name, column) in VECTOR_FOLDERS.items()
    ]
    return pl.concat(pl.collect_all(parts))


def attach_vectors(texts: pl.DataFrame, stored: pl.DataFrame, encode: Encode | None = None) -> Vectors:
    """Return one vector per distinct text of ``texts`` (``translation``, ``key``, ``text``).

    A text takes the ``stored`` vector of its own folder, else the stored vector of the same text.
    Texts with neither raise ``ValueError``, unless ``encode`` is given: they are embedded with it
    (``embedding.embed_missing``, canary first).
    """
    pool = texts.with_columns(id=pl.concat_str("translation", "key", separator=":"))
    found = _borrow(pool, pool.join(stored, on=["translation", "key"]).select("id", "vector"))
    missing = pool.height - found.height
    record: dict[str, Any] = {"texts": pool.height, "missing": missing, "embedding": None}
    if missing and encode is None:
        msg = (
            f"{missing:,} of {pool.height:,} English texts have no stored vector: embed them with the"
            " corpus' model (--model-dir), or wait for NoeFlandre/GeoReSeT-Corpus#130"
        )
        raise ValueError(msg)
    if missing and encode is not None:
        embedded, record["embedding"] = embed_missing(pool.select("id", "text"), found, encode)
        found = _borrow(pool, embedded.with_columns(pl.col("vector").cast(VECTOR)))
    vectors = pool.join(found, on="id").select("translation", "key", pl.col("vector").cast(VECTOR))
    return Vectors(vectors, record)


def _borrow(pool: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    """Add to ``found`` the vector of the same text for the ids of ``pool`` it lacks."""
    lacking = pool.join(found, on="id", how="anti")
    return pl.concat([found, fill_by_text(pool, found).join(lacking, on="id", how="semi")])


def place_vectors(rows: pl.DataFrame, places: pl.DataFrame) -> pl.DataFrame:
    """Return one row per place with a sentence in ``rows``, in the order of ``places`` (``COLUMNS``).

    ``rows`` holds ``id``, ``polygon_id``, ``translation``, ``text`` and ``vector``. A place's ``text``
    is the re-normalised mean of the vectors of its distinct texts, as a list of float32.
    """
    distinct = rows.sort("id").unique(["polygon_id", "text"], keep="first", maintain_order=True)
    counts = distinct.group_by("polygon_id").agg(
        pl.len().cast(pl.Int64).alias("n_sentences"),
        (pl.col("translation") == ORIGINAL).sum().cast(pl.Int64).alias("n_original"),
        (pl.col("translation") == NLLB).sum().cast(pl.Int64).alias("n_translated"),
    )
    table = _means(distinct).join(counts, on="polygon_id")
    return places.select("polygon_id").join(table, on="polygon_id", maintain_order="left").select(COLUMNS)


def _means(rows: pl.DataFrame) -> pl.DataFrame:
    """Return ``polygon_id`` and ``text``, the re-normalised mean vector of each place's rows."""
    ordered = rows.sort("polygon_id")
    firsts = (
        ordered.with_row_index("row").group_by("polygon_id", maintain_order=True).agg(pl.col("row").first())
    )
    starts = firsts["row"].cast(pl.Int64).to_numpy()
    matrix = ordered["vector"].cast(VECTOR).to_numpy().reshape(-1, DIMENSIONS)
    sums = np.add.reduceat(matrix, starts, axis=0) if starts.size else matrix
    means = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    return pl.DataFrame(
        {"polygon_id": firsts["polygon_id"], "text": means},
        schema={"polygon_id": rows.schema["polygon_id"], "text": VECTOR},
    ).with_columns(pl.col("text").cast(pl.List(pl.Float32)))


def build_texts(
    corpus: TextCorpus,
    places: pl.DataFrame,
    definitions: Sequence[str],
    stored: Callable[[pl.DataFrame], pl.DataFrame],
    encode: Encode | None = None,
) -> TextRun:
    """Return the place vectors of each definition; ``stored`` reads the vectors of the needed texts."""
    selected = select_texts(corpus, definitions)
    needed = distinct_texts(selected)
    found = attach_vectors(needed, stored(needed), encode)
    tables = {
        name: place_vectors(rows.join(found.vectors, on=["translation", "key"]), places)
        for name, rows in selected.items()
    }
    return TextRun(tables, found.record)


def sentence_bins(counts: pl.Series) -> dict[str, int]:
    """Return how many places fall in each bin of sentences per place (``BINS``)."""
    return {name: int(counts.is_between(low, high).sum()) for name, low, high in BINS}


def describe(table: pl.DataFrame) -> dict[str, Any]:
    """Return the places of a definition's table, its sentences by source and per place."""
    sentences = int(table["n_sentences"].sum())
    translated = int(table["n_translated"].sum())
    return {
        "places": table.height,
        "sentences": sentences,
        "original": int(table["n_original"].sum()),
        "translated": translated,
        "translated_share": translated / sentences if sentences else 0.0,
        "bins": sentence_bins(table["n_sentences"]),
    }


def write_texts(run: TextRun, root: Path, *, revision: str, vectors_revision: str) -> None:
    """Write each definition's table (``text_file``) and a summary of the run (``SUMMARY_FILE``)."""
    root.mkdir(parents=True, exist_ok=True)
    for name, table in run.tables.items():
        table.write_parquet(root / text_file(name))
    summary = {
        "revision": revision,
        "vectors_revision": vectors_revision,
        "rounds": ROUND_OF,
        "vectors": run.vectors,
        "definitions": {name: describe(table) for name, table in run.tables.items()},
    }
    (root / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
