"""Fold the land-use relevance benchmark into the dataset's ``benchmarks/relevance/`` folder.

The benchmark (``NoeFlandre/benchmark-llms-landuse-relevance``) is the human-labelled gold set that chose the
labelling models, with every model's answers on it. It holds one JSON file per run and language, 4,435 in
all. Here those become three tables:

* ``items.parquet``: the gold set, 25,500 sentences in 85 languages. These are the rows of the human set
  ``NoeFlandre/landuse-sentence-relevance-golden-human-set``, with the item ids the runs use.
* ``runs.parquet``: one row per run file, with its source ``path``, its metrics as columns, and its
  ``metadata`` and ``speed`` as JSON text (their keys differ from one runtime to the next).
* ``predictions.parquet``: one row per item a run judged. Fields that only some runtimes write (tokens,
  latency, label scores) are kept as JSON text in ``extra``.

The summary tables, audits and figures are copied unchanged under ``reports/``. Nothing is lost:
:func:`fold` rebuilds every run file from the tables and compares it with the source before it returns.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl

from georeset import hub

CORPUS = "NoeFlandre/GeoReSeT-Corpus"
BENCHMARK = "NoeFlandre/benchmark-llms-landuse-relevance"
GOLD = "NoeFlandre/landuse-sentence-relevance-golden-human-set"
# Their last full revisions: both datasets are now stubs that point at FOLDER, so main holds no data.
REVISIONS = {
    BENCHMARK: hub.Revision("abd1e83ef15299b898d756800f556919451b9fdf"),
    GOLD: hub.Revision("b821a89f092a8c2ae68db21399148fec0b94e3c0"),
}
FOLDER = "benchmarks/relevance"
# Files of the benchmark copied unchanged, by their path there; the archived runs' predictions are folded.
REPORTS = (
    "SNAPSHOT_STATUS.md",
    "aggregates.csv",
    "leaderboard.csv",
    "scoring_summary.csv",
    "threshold_sweep.csv",
    "docs/results-and-methodology.md",
    "figures/pareto-frontier.png",
)
ARCHIVE = "results"  # runs published apart, each with its own manifest and audits
GOLD_MAP = "assets/v3-world-distribution.png"  # the gold set's world map, from the human set's repo
FIELDS = ("item_id", "expected", "predicted", "raw_output", "truncated")
METRICS = pl.Struct(
    {
        "accuracy": pl.Float64,
        "balanced_accuracy": pl.Float64,
        "confusion": pl.Struct(
            dict.fromkeys(
                ("false_negative", "false_positive", "true_negative", "true_positive", "unparsed"), pl.Int64
            )
        ),
        "f1": pl.Float64,
        "matthews_corrcoef": pl.Float64,
        "n_items": pl.Int64,
        "precision": pl.Float64,
        "recall": pl.Float64,
        "unparsed_rate": pl.Float64,
    }
)


def run_files(root: Path) -> list[Path]:
    """Every run file of the benchmark at ``root``: ``<language>/<run>.json`` and the archived runs'."""
    current = (path for path in root.glob("*/*.json") if path.parent.name not in {ARCHIVE, "data"})
    return sorted([*current, *root.glob(f"{ARCHIVE}/*/predictions/*.json")])


def run_key(path: Path, root: Path) -> tuple[str, str]:
    """``(run, language)`` of a run file: an archived run is named by its folder and its file by language."""
    relative = path.relative_to(root)
    if relative.parts[0] == ARCHIVE:
        return relative.parts[1], path.stem
    return path.stem, relative.parts[0]


def _text(value: object) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def _prediction(key: dict[str, str], item: dict[str, Any]) -> dict[str, Any]:
    """One predictions row: the fields every runtime writes, the others as JSON text in ``extra``."""
    extra = {name: value for name, value in item.items() if name not in FIELDS}
    return {**key, **{field: item[field] for field in FIELDS}, "extra": _text(extra or None)}


def _rows(root: Path) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]]]]:
    for path in run_files(root):
        source = json.loads(path.read_text())
        run, language = run_key(path, root)
        key = {"run": run, "language": language}
        yield (
            {
                "path": path.relative_to(root).as_posix(),
                **key,
                "model_id": source["metadata"]["model_id"],
                "metrics": source["metrics"],
                "metadata": _text(source["metadata"]),
                "speed": _text(source.get("speed")),
            },
            [_prediction(key, item) for item in source["predictions"]],
        )


def tables(root: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The runs and the predictions of the benchmark at ``root``."""
    runs, predictions = [], []
    for run, items in _rows(root):
        runs.append(run)
        predictions.extend(items)
    runs_schema = {"path": pl.String, "run": pl.String, "language": pl.String, "model_id": pl.String}
    return (
        pl.DataFrame(
            runs, schema={**runs_schema, "metrics": METRICS, "metadata": pl.String, "speed": pl.String}
        ),
        pl.DataFrame(
            predictions,
            schema={
                "run": pl.String,
                "language": pl.String,
                "item_id": pl.String,
                "expected": pl.String,
                "predicted": pl.String,
                "raw_output": pl.String,
                "truncated": pl.Boolean,
                "extra": pl.String,
            },
        ),
    )


def restore(run: dict[str, Any], predictions: pl.DataFrame) -> dict[str, Any]:
    """The run file that ``run`` (a row of the runs table) and its ``predictions`` rows were folded from."""
    source = {
        "metadata": json.loads(run["metadata"]),
        "metrics": run["metrics"],
        "predictions": [
            {**{field: item[field] for field in FIELDS}, **json.loads(item["extra"] or "{}")}
            for item in predictions.iter_rows(named=True)
        ],
    }
    if run["speed"] is not None:
        source["speed"] = json.loads(run["speed"])
    return source


def check(root: Path, runs: pl.DataFrame, predictions: pl.DataFrame) -> None:
    """Raise unless every run file under ``root`` is restored exactly from ``runs`` and ``predictions``."""
    by_run = predictions.partition_by("run", "language", as_dict=True, maintain_order=True)
    for run in runs.iter_rows(named=True):
        items = by_run.get((run["run"], run["language"]), predictions.clear())
        if restore(run, items) != json.loads((root / run["path"]).read_text()):
            raise ValueError(f"{run['path']} is not restored exactly from the folded tables")


def fold(benchmark: Path, gold: Path, out: Path) -> list[Path]:
    """Write the benchmark at ``benchmark`` as ``out/benchmarks/relevance/``; returns the files written.

    ``gold`` is the human set's snapshot. Only its world map is copied, because the benchmark's
    ``data/train.csv`` already holds its rows, with ids.
    """
    folder = out / FOLDER
    (folder / "reports").mkdir(parents=True, exist_ok=True)
    runs, predictions = tables(benchmark)
    check(benchmark, runs, predictions)
    items = (
        pl.read_csv(benchmark / "data" / "train.csv", infer_schema=False)
        .with_columns(pl.col("latitude", "longitude").cast(pl.Float64))
        .rename({"latitude": "lat", "longitude": "lon"})
    )  # the coordinate names of every GeoReSeT table
    written = []
    for name, frame in (("items", items), ("runs", runs), ("predictions", predictions)):
        path = folder / f"{name}.parquet"
        frame.write_parquet(path, compression="zstd", statistics=True)
        written.append(path)
    for source, name in reports(benchmark, gold):
        target = folder / "reports" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        written.append(Path(shutil.copyfile(source, target)))
    return written


def reports(benchmark: Path, gold: Path) -> list[tuple[Path, str]]:
    """``(source, name under reports/)`` of every file copied unchanged.

    Top-level reports keep their file name. An archived run keeps its folder, without its predictions,
    which are folded into the tables.
    """
    archived = sorted(path for path in (benchmark / ARCHIVE).glob("*/*") if path.is_file())
    return [
        *((benchmark / name, Path(name).name) for name in REPORTS),
        *((path, path.relative_to(benchmark / ARCHIVE).as_posix()) for path in archived),
        (gold / GOLD_MAP, Path(GOLD_MAP).name),
    ]


def run(pr: int, scratch: Path) -> list[str]:
    """Fold the benchmark at its pinned revision into pull request ``pr`` of the dataset, in one commit.

    Returns the paths committed. The human set's revision is pinned the same way. The pull request is
    merged only after review, so ``main`` never shows a half-copied folder.
    """
    revisions = REVISIONS
    hub.snapshot(BENCHMARK, revisions[BENCHMARK], scratch / "benchmark", ["*"])
    hub.snapshot(GOLD, revisions[GOLD], scratch / "gold", [GOLD_MAP])
    out = scratch / "out"
    files = {
        path.relative_to(out).as_posix(): path for path in fold(scratch / "benchmark", scratch / "gold", out)
    }
    message = (
        f"Fold {BENCHMARK} @ {revisions[BENCHMARK][:7]} and {GOLD} @ {revisions[GOLD][:7]} into {FOLDER}"
    )
    hub.add_to_pr(CORPUS, pr, files, message)
    return sorted(files)
