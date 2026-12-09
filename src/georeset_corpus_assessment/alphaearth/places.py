"""E0 step 1: the places kept, their level-1 gold and their region splits.

A place is one OSM polygon of the corpus. It is kept when, in this order:

1. it has an EUNIS label: at least one class covering a tenth of the polygon or more
   (``pool.GOLD_MIN_SHARE``), ``NODATA`` left out; its gold is those classes rolled up to level 1;
2. it has at least one relevant English sentence (written in English or translated by NLLB) from a
   document linked to this polygon only (``pool.ONE_POLYGON``), relevant meaning either labelling
   round said ``yes``. The stricter definitions are applied per run by the text step, so that every
   run draws from this one sample;
3. its area is 100 km² or less;
4. it is among the first ``PLACES`` of the Assessment's seeded round-robin over the H3
   resolution-5 cells of the polygons' points (``sampling.round_robin``, seed 42).

Each seed of ``SPLIT_SEEDS`` then splits the places by their resolution-2 parent cell: the
Assessment's test area (``knn.choose_test_area``, ``knn.TEST_SHARE`` of the parents), then
``VALIDATION_SHARE`` of the remaining parents for validation, the rest for training. The rows stay in
sample order, so any head of the table is balanced across cells.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.identifiers import Cell
from georeset_corpus_assessment.knn import TEST_SHARE, choose_test_area, with_parent
from georeset_corpus_assessment.pool import (
    NLLB,
    ONE_POLYGON,
    ORIGINAL,
    add_cells,
    attach_gold,
    landuse_ids,
)
from georeset_corpus_assessment.prepare import DECISION_COLUMNS, LABEL_COLUMNS, compact_labels
from georeset_corpus_assessment.prompt import EXCLUDED
from georeset_corpus_assessment.sampling import round_robin

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

PLACES = 150_000
SAMPLE_SEED = settings.SEED
# One split per seed: the probes are scored on each, and reported as mean and spread over the three.
SPLIT_SEEDS = (42, 43, 44)
MAX_AREA_M2 = 100e6  # 100 km²
VALIDATION_SHARE = 0.1
TRAIN, VALIDATION, TEST = "train", "validation", "test"
SPLITS = (TRAIN, VALIDATION, TEST)
# Where a relevant sentence's English comes from: written in English, or translated by NLLB.
ENGLISH = (ORIGINAL, NLLB)
# Both labelling rounds: a sentence is relevant when either says yes.
ROUNDS = tuple(settings.LABELLING_ROUNDS)
GOLD = "gold_l1"
# The rules, in the order they are applied, named as the counts of what each leaves.
RULES = ("polygons", "eunis_label", "english_sentence", "area", "sample")
PLACES_FILE = "places.parquet"
SELECTION_FILE = "places.json"

# The local copy of the corpus: what is read of it, and from where (also the download's patterns).
SENTENCES = "data/*/*/*.parquet"
SHAPES = "polygons/shapes/*.parquet"
LABELS = "polygons/eunis/*.parquet"
SENTENCE_COLUMNS = ["id", "polygon_ids", "translation"]
SHAPE_COLUMNS = ["polygon_id", "osm_tag", "lat", "lon", "area_m2"]


def split_column(seed: int) -> str:
    """Return the name of the column that holds each place's split under ``seed``."""
    return f"split_{seed}"


COLUMNS = (
    "polygon_id",
    "lat",
    "lon",
    "area_m2",
    "osm_tag",
    "cell",
    "parent",
    *(split_column(seed) for seed in SPLIT_SEEDS),
    GOLD,
)


@dataclass(frozen=True)
class Corpus:
    """The tables of the corpus the selection reads; ``decisions`` by labelling round."""

    sentences: pl.DataFrame
    decisions: Mapping[str, pl.DataFrame]
    labels: pl.DataFrame
    shapes: pl.DataFrame


@dataclass(frozen=True)
class Selection:
    """The places (``COLUMNS``, in sample order) and how many each rule left (``RULES``)."""

    places: pl.DataFrame
    counts: dict[str, int]


def corpus_patterns(rounds: Iterable[str]) -> list[str]:
    """Return the patterns of the corpus files to download: those ``read_corpus`` reads."""
    return [SENTENCES, SHAPES, LABELS, *(settings.LABELLING_ROUNDS[name] for name in rounds)]


def read_corpus(folder: Path, rounds: Iterable[str]) -> Corpus:
    """Read the columns the selection needs from a local copy of the corpus."""
    return Corpus(
        sentences=_read(folder, SENTENCES, SENTENCE_COLUMNS),
        decisions={name: _read(folder, settings.LABELLING_ROUNDS[name], DECISION_COLUMNS) for name in rounds},
        labels=_read(folder, LABELS, LABEL_COLUMNS),
        shapes=_read(folder, SHAPES, SHAPE_COLUMNS),
    )


def _read(folder: Path, pattern: str, columns: list[str]) -> pl.DataFrame:
    return pl.scan_parquet(folder / pattern).select(columns).collect()


def with_gold(places: pl.DataFrame, labels: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Keep the places with a level-1 gold, as the list of strings ``gold_l1``.

    The gold rule is the pool's (``pool.attach_gold``): every class covering a tenth of the polygon
    or more. ``NODATA`` is never a class; the others are rolled up to their level-1 ancestor.
    """
    coded = attach_gold(places, compact_labels(labels))
    gold = [_level_one(codes, legend) for codes in coded["gold_codes"].to_list()]
    return (
        coded.with_columns(pl.Series(GOLD, gold, dtype=pl.List(pl.String)))
        .filter(pl.col(GOLD).list.len() > 0)
        .drop("gold_codes")
    )


def _level_one(codes: Iterable[int], legend: Legend) -> list[str]:
    return sorted(legend.roll_up(legend.identifiers_for_codes(codes) - EXCLUDED, 1))


def relevant_ids(decisions: Iterable[pl.DataFrame]) -> pl.DataFrame:
    """Return the ids of the sentences that any of the labelling rounds said ``yes`` to."""
    return pl.concat([landuse_ids(table, "yes") for table in decisions]).unique()


def english_sentences(sentences: pl.DataFrame, relevant: pl.DataFrame) -> pl.DataFrame:
    """Return the relevant English sentences of one polygon each: ``id``, ``polygon_id``, ``translation``.

    English means ``translation`` is ``original`` or ``nllb``; the corpus' other values (not
    translated) never count.
    """
    return (
        sentences.filter(pl.col("translation").is_in(list(ENGLISH)) & ONE_POLYGON)
        .join(relevant, on="id", how="semi")
        .select("id", pl.col("polygon_ids").list.first().alias("polygon_id"), "translation")
    )


def within_area(places: pl.DataFrame, max_area_m2: float = MAX_AREA_M2) -> pl.DataFrame:
    """Keep the places of ``max_area_m2`` or less; an unknown area is not kept."""
    return places.filter(pl.col("area_m2") <= max_area_m2)


def sample_places(places: pl.DataFrame, size: int, seed: int = SAMPLE_SEED) -> pl.DataFrame:
    """Return the first ``size`` places of the seeded round-robin over their ``cell``, in that order."""
    order = round_robin(places.rename({"polygon_id": "id"}), seed).head(size)
    return order.rename({"id": "polygon_id"}).select(places.columns)


def split_regions(parents: Iterable[Cell], seed: int) -> dict[str, frozenset[Cell]]:
    """Return the parent cells of each split under ``seed``: test, then validation, then train."""
    distinct = frozenset(parents)
    test = choose_test_area(distinct, seed, TEST_SHARE)
    validation = choose_test_area(distinct - test, seed, VALIDATION_SHARE)
    return {TRAIN: distinct - test - validation, VALIDATION: validation, TEST: test}


def with_splits(places: pl.DataFrame, seeds: Sequence[int] = SPLIT_SEEDS) -> pl.DataFrame:
    """Add each place's split under every seed (``split_column``), from its ``parent``."""
    parents = [Cell(parent) for parent in places["parent"].to_list()]
    return places.with_columns(
        pl.col("parent")
        .replace_strict(_split_of(parents, seed), return_dtype=pl.String)
        .alias(split_column(seed))
        for seed in seeds
    )


def _split_of(parents: Iterable[Cell], seed: int) -> dict[str, str]:
    return {parent: name for name, area in split_regions(parents, seed).items() for parent in area}


def split_counts(places: pl.DataFrame, seeds: Sequence[int] = SPLIT_SEEDS) -> dict[int, dict[str, int]]:
    """Return how many places each split holds, per seed."""
    return {
        seed: {name: int((places[split_column(seed)] == name).sum()) for name in SPLITS} for seed in seeds
    }


def select_places(corpus: Corpus, legend: Legend, *, size: int = PLACES) -> Selection:
    """Apply the rules in order, then sample and split; count what each rule leaves."""
    labelled = with_gold(corpus.shapes, corpus.labels, legend)
    sentences = english_sentences(corpus.sentences, relevant_ids(corpus.decisions.values()))
    described = labelled.join(sentences.select("polygon_id"), on="polygon_id", how="semi")
    small = within_area(described)
    sample = sample_places(add_cells(small), size)
    kept = (corpus.shapes, labelled, described, small, sample)
    counts = dict(zip(RULES, (table.height for table in kept), strict=True))
    return Selection(with_splits(with_parent(sample)).select(COLUMNS), counts)


def write_selection(selection: Selection, root: Path, *, revision: str) -> None:
    """Write the places (``PLACES_FILE``) and a summary of the selection (``SELECTION_FILE``)."""
    root.mkdir(parents=True, exist_ok=True)
    selection.places.write_parquet(root / PLACES_FILE)
    summary = {
        "revision": revision,
        "rounds": list(ROUNDS),
        "sample_seed": SAMPLE_SEED,
        "counts": selection.counts,
        "splits": split_counts(selection.places),
    }
    (root / SELECTION_FILE).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
