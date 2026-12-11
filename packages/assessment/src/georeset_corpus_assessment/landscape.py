"""Photo evals sliced by how much each photo looks like a landscape.

Every photo of the photo dataset has a SigLIP2 landscape score (``scores/`` of
``NoeFlandre/GeoReSeT-geotagged-photos``): high for open views of the land, low for
close-ups, people, text and maps. The photos of an eval's sample are ranked by
that score and cut into equal parts, thirds and tenths, on the sample alone. Each
part is then scored as its own slice, with no new model run, for the language
model and the nearest neighbours at every k, the way ``breakdown`` slices by
source. Each photo folder gets three small tables under ``landscape/``:

- ``metrics.parquet``: micro and macro F1 of each part, at every level, with their
  95% bootstrap intervals, the part's size and its range of scores. The
  ``majority`` method is a baseline, at level 1 only: every photo of a part gets
  that part's most frequent true class.
- ``gold_labels.parquet``: how often each class is the truth in each part. Parts
  are not reweighted to one class mix, so a score gap between them can come from
  easier classes as well as from better captions; this table shows by how much.
- ``classes.parquet``: the language model's precision, recall and F1 for each true
  class of each part, at every level, so one class can be followed across parts
  with the class mix held out.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import polars as pl

from georeset_corpus_assessment.breakdown import (
    ALL_SOURCES,
    BY_SOURCE_SCHEMA,
    Breakdown,
    breakdown,
)
from georeset_corpus_assessment.metrics import f1
from georeset_corpus_assessment.prompt import DESCRIPTIONS
from georeset_corpus_assessment.scoring import label_sets

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

LANDSCAPE_DIR = "landscape"
LANDSCAPE_SCORES = f"{LANDSCAPE_DIR}/metrics.parquet"
LANDSCAPE_GOLD = f"{LANDSCAPE_DIR}/gold_labels.parquet"
LANDSCAPE_CLASSES = f"{LANDSCAPE_DIR}/classes.parquet"
# The charts of the root card, drawn from every photo pool's tables.
LANDSCAPE_FIGURE = "assets/landscape.png"
LANDSCAPE_CLASSES_FIGURE = "assets/landscape_classes.png"
# Example photos of each tenth, and their credits.
EXAMPLES_FIGURE = "assets/landscape_examples.jpg"
EXAMPLES_CREDITS = "assets/landscape_examples.csv"
SCORE_MODEL = "google/siglip2-base-patch16-224"
# Each binning cuts the sample into this many parts of equal size.
BINNINGS = {"tercile": 3, "decile": 10}
SCORE_COLUMNS = [
    "binning",
    "bin",
    "score_low",
    "score_high",
    *(column for column in BY_SOURCE_SCHEMA if column != "source"),
]
# The baseline method: each part's most frequent true class, for every photo of it.
MAJORITY = "majority"
CLASS_SCHEMA = {
    "binning": pl.String,
    "bin": pl.Int64,
    "level": pl.Int64,
    "identifier": pl.String,
    "name": pl.String,
    "photos": pl.Int64,
    "precision": pl.Float64,
    "recall": pl.Float64,
    "f1": pl.Float64,
}


@dataclass(frozen=True)
class Landscape:
    """A photo pool's scores per landscape-score bin, its gold and its class scores."""

    scores: pl.DataFrame
    gold: pl.DataFrame
    classes: pl.DataFrame


def photo_scores(shard: pl.DataFrame) -> pl.DataFrame:
    """Return the ``id`` (``platform/photo_id``) and ``score`` of each scored photo."""
    return shard.select(
        pl.concat_str([pl.col("platform"), pl.col("photo_id").cast(pl.String)], separator="/").alias("id"),
        pl.col("score_landscape").alias("score"),
    )


def score_bins(scores: pl.DataFrame, ids: pl.Series, binnings: Mapping[str, int] = BINNINGS) -> pl.DataFrame:
    """Return the ``bin`` (from 1, lowest scores) of each photo of ``ids``, per binning.

    Bins are cut on the photos of ``ids`` alone, into parts of equal size; ties are
    broken by id, so the cut does not depend on row order.
    """
    sample = pl.DataFrame({"id": ids}).join(scores, on="id", how="left")
    missing = sample["score"].null_count()
    if missing:
        noun = "photo has" if missing == 1 else "photos have"
        message = f"{missing} {noun} no landscape score"
        raise ValueError(message)
    ranked = sample.sort(["score", "id"]).with_row_index("rank")
    return pl.concat(
        ranked.select(
            "id",
            "score",
            pl.lit(name).alias("binning"),
            (pl.col("rank") * parts // ranked.height + 1).cast(pl.Int64).alias("bin"),
        )
        for name, parts in binnings.items()
    )


def landscape(
    model: pl.DataFrame,
    knn: pl.DataFrame | None,
    scores: pl.DataFrame,
    legend: Legend,
) -> Landscape:
    """Score the model's and the neighbours' answers in each landscape-score bin.

    ``model`` and ``knn`` are as for ``breakdown``; the bins are cut on the model's
    sample, which holds the neighbours' test photos.
    """
    bins = score_bins(scores, model["id"])
    ranges = bins.group_by("binning", "bin").agg(
        score_low=pl.col("score").min(), score_high=pl.col("score").max()
    )
    sources = {name: _as_sources(bins, name) for name in BINNINGS}
    parts = {name: breakdown(model, knn, part, legend) for name, part in sources.items()}
    gold = pl.concat(
        _by_bin(name, part.gold_labels.filter(pl.col("source") != ALL_SOURCES))
        for name, part in parts.items()
    )
    return Landscape(
        _metrics(parts, model, sources, legend)
        .join(ranges, on=["binning", "bin"])
        .select(SCORE_COLUMNS)
        .sort("binning", "method", "k", "bin", "level"),
        gold.sort("binning", "sample", "bin", "level", maintain_order=True),
        _classes(model, sources, legend),
    )


def _classes(model: pl.DataFrame, sources: dict[str, pl.DataFrame], legend: Legend) -> pl.DataFrame:
    """Return the model's per-class scores in every bin of every binning."""
    return pl.DataFrame(
        [(name, *row) for name, part in sources.items() for row in _class_rows(model, part, legend)],
        schema=CLASS_SCHEMA,
        orient="row",
    )


def _metrics(
    parts: dict[str, Breakdown],
    model: pl.DataFrame,
    sources: dict[str, pl.DataFrame],
    legend: Legend,
) -> pl.DataFrame:
    """Return every method's scores per bin, the majority baseline's last."""
    return pl.concat(
        [
            *(_by_bin(name, part.by_source) for name, part in parts.items()),
            *(_majority(name, model, part, legend) for name, part in sources.items()),
        ]
    )


def _majority(binning: str, model: pl.DataFrame, sources: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Score, at level 1, each part's most frequent true class given to all its photos.

    A tie goes to the first identifier.
    """
    rows = model.join(sources, on="id")
    top = {str(source): _most_frequent(part, legend) for (source,), part in rows.group_by("source")}
    answers = rows.select(
        "id",
        "gold_identifiers",
        pl.concat_list(pl.col("source").replace_strict(top)).alias("predicted"),
    )
    scored = breakdown(answers, None, sources, legend).by_source
    return _by_bin(
        binning,
        scored.filter(pl.col("level") == 1).with_columns(method=pl.lit(MAJORITY)),
    )


def _most_frequent(part: pl.DataFrame, legend: Legend) -> str:
    counts = Counter(
        label for labels in label_sets(part["gold_identifiers"]) for label in legend.roll_up(labels, 1)
    )
    return min(counts, key=lambda label: (-counts[label], label))


def _class_rows(model: pl.DataFrame, sources: pl.DataFrame, legend: Legend) -> list[tuple[object, ...]]:
    """Return each part's rows of per-class scores, at every level."""
    rows = model.join(sources, on="id").with_columns(pl.col("source").cast(pl.Int64))
    return [
        (part_bin, level, *scores)
        for part_bin in sorted(rows["source"].unique())
        for level in legend.levels
        for scores in _class_scores(rows.filter(pl.col("source") == part_bin), level, legend)
    ]


def _class_scores(part: pl.DataFrame, level: int, legend: Legend) -> list[tuple[object, ...]]:
    """Return each true class's name, photos, precision, recall and F1, most first."""
    hits, guesses, truths = _class_counts(part, level, legend)
    return [
        (
            label,
            DESCRIPTIONS.get(label) or legend.name_of(label),
            truths[label],
            hits[label] / guesses[label] if guesses[label] else 0.0,
            hits[label] / truths[label],
            f1(hits[label], guesses[label] - hits[label], truths[label] - hits[label]),
        )
        for label in sorted(truths, key=lambda label: (-truths[label], label))
    ]


def _class_counts(
    part: pl.DataFrame, level: int, legend: Legend
) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Return each class's hits, answers and truths at a level."""
    hits: Counter[str] = Counter()
    guesses: Counter[str] = Counter()
    truths: Counter[str] = Counter()
    for truth, guess in zip(label_sets(part["gold_identifiers"]), label_sets(part["predicted"]), strict=True):
        rolled = legend.roll_up(truth, level), legend.roll_up(guess, level)
        hits.update(rolled[0] & rolled[1])
        guesses.update(rolled[1])
        truths.update(rolled[0])
    return hits, guesses, truths


def _as_sources(bins: pl.DataFrame, binning: str) -> pl.DataFrame:
    """Return one binning's bins as the ``source`` of each photo."""
    return bins.filter(pl.col("binning") == binning).select(
        "id", pl.col("bin").cast(pl.String).alias("source")
    )


def _by_bin(binning: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Turn a per-source table back into one keyed by binning and bin."""
    return frame.select(
        pl.lit(binning).alias("binning"),
        pl.col("source").cast(pl.Int64).alias("bin"),
        pl.exclude("source"),
    )


def write_landscape(folder: Path, tables: Landscape) -> list[Path]:
    """Write the three tables under ``folder``; return their paths."""
    paths = [
        folder / LANDSCAPE_SCORES,
        folder / LANDSCAPE_GOLD,
        folder / LANDSCAPE_CLASSES,
    ]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for path, table in zip(paths, (tables.scores, tables.gold, tables.classes), strict=True):
        table.write_parquet(path)
    return paths


def read_landscape(folder: Path) -> Landscape | None:
    """Read the tables of a photo folder, or ``None`` when it has none."""
    if not (folder / LANDSCAPE_SCORES).exists():
        return None
    return Landscape(
        pl.read_parquet(folder / LANDSCAPE_SCORES),
        pl.read_parquet(folder / LANDSCAPE_GOLD),
        pl.read_parquet(folder / LANDSCAPE_CLASSES),
    )


def tenth_change(tables: Landscape) -> float:
    """Return the language model's level-1 micro F1, top tenth minus bottom tenth."""
    tenths = tables.scores.filter(
        pl.col("binning") == "decile",
        pl.col("level") == 1,
        pl.col("method") == "model",
    ).sort("bin")
    change = tenths["micro_f1"][-1] - tenths["micro_f1"][0]
    return cast("float", change)  # pragma: no mutate (types only)


def frequent_classes(tables: Landscape, count: int) -> list[str]:
    """Return the ``count`` most frequent level-1 true classes of the sample."""
    totals = (
        _level_one(tables, "decile")
        .group_by("identifier")
        .agg(pl.col("photos").sum())
        .sort(["photos", "identifier"], descending=[True, False])
    )
    frequent = totals["identifier"].head(count).to_list()
    return cast("list[str]", frequent)  # pragma: no mutate (types only)


def third_change(tables: Landscape, identifier: str) -> float | None:
    """Return a class's F1 in the top third minus the bottom one, if in both."""
    thirds = _level_one(tables, "tercile").filter(pl.col("identifier") == identifier)
    ends = dict(zip(thirds["bin"], thirds["f1"], strict=True))
    top = BINNINGS["tercile"]
    if 1 not in ends or top not in ends:
        return None
    change = ends[top] - ends[1]
    return cast("float", change)  # pragma: no mutate (types only)


def class_name(tables: Landscape, identifier: str) -> str:
    """Return a class's name, up to its first colon or comma, or its identifier."""
    names = tables.classes.filter(pl.col("identifier") == identifier)
    name = names["name"][0] if names.height else None
    short = (name or identifier).split(":")[0].split(",")[0]
    return cast("str", short)  # pragma: no mutate (types only)


def shrinking_class(tables: Landscape) -> tuple[str, int, int]:
    """Return the class that loses most photos from the bottom to the top third.

    With its photos in the bottom third and in the top one.
    """
    top = BINNINGS["tercile"]
    counts = (
        _level_one(tables, "tercile")
        .filter(pl.col("bin").is_in([1, top]))
        .pivot(on="bin", index="identifier", values="photos")
        .fill_null(0)
        .sort(pl.col(str(top)) - pl.col("1"), "identifier")
    )
    shrinking = counts.row(0)
    return cast("tuple[str, int, int]", shrinking)  # pragma: no mutate (types only)


def class_f1(tables: Landscape, identifier: str, third: int) -> float:
    """Return the model's F1 on a class in a third (1 is the bottom one)."""
    rows = _level_one(tables, "tercile").filter(pl.col("bin") == third, pl.col("identifier") == identifier)
    f1 = rows["f1"][0]
    return cast("float", f1)  # pragma: no mutate (types only)


def third_micro_f1(tables: Landscape, third: int) -> float:
    """Return the model's level-1 micro F1 over a whole third."""
    rows = tables.scores.filter(
        pl.col("binning") == "tercile",
        pl.col("bin") == third,
        pl.col("level") == 1,
        pl.col("method") == "model",
    )
    micro_f1 = rows["micro_f1"][0]
    return cast("float", micro_f1)  # pragma: no mutate (types only)


def _level_one(tables: Landscape, binning: str) -> pl.DataFrame:
    return tables.classes.filter(pl.col("binning") == binning, pl.col("level") == 1)
