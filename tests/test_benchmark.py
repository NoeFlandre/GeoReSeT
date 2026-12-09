import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from georeset import benchmark

METRICS = {
    "accuracy": 0.5,
    "balanced_accuracy": 0.5,
    "confusion": {
        "false_negative": 1,
        "false_positive": 0,
        "true_negative": 0,
        "true_positive": 1,
        "unparsed": 0,
    },
    "f1": 0.6666666666666666,
    "matthews_corrcoef": 0.0,
    "n_items": 2,
    "precision": 1.0,
    "recall": 0.5,
    "unparsed_rate": 0.0,
}
PLAIN = {
    "metadata": {"model_id": "org/plain", "language": "fr", "seed": 0},
    "metrics": METRICS,
    "predictions": [
        {"expected": "yes", "item_id": "a", "predicted": "yes", "raw_output": "yes", "truncated": False},
        {"expected": "yes", "item_id": "b", "predicted": "no", "raw_output": "no", "truncated": True},
    ],
}
FAST = {
    "metadata": {"model_id": "org/fast", "language": "fr", "runtime": "sglang", "draft_model_id": "d"},
    "metrics": METRICS,
    "predictions": [
        {
            "expected": "no",
            "item_id": "a",
            "predicted": "no",
            "raw_output": "no",
            "truncated": False,
            "generated_tokens": 3,
            "latency_seconds": 0.12345678901234,
            "parse_mode": None,
        }
    ],
    "speed": {"sentences_per_second": 12.5, "wall_seconds": None},
}
ARCHIVED = {
    **PLAIN,
    "metadata": {"model_id": "org/archived"},
    "predictions": [{**PLAIN["predictions"][0], "label_scores": {"no": 0.25, "yes": 0.75}}],
}


def _put(root: Path, name: str, content: object) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content) if not isinstance(content, str) else content)


@pytest.fixture
def snapshots(tmp_path):
    bench, gold = tmp_path / "bench", tmp_path / "gold"
    _put(bench, "fr/org__plain.json", PLAIN)
    _put(bench, "fr/org__fast+draft.json", FAST)
    _put(bench, "results/archive-v1/predictions/fr.json", ARCHIVED)
    _put(bench, "results/archive-v1/run-manifest.json", {"run_id": "archive-v1"})
    _put(
        bench,
        "data/train.csv",
        "item_id,language,sentence,label,latitude,longitude\na,fr,Une forêt.,yes,1.5,-2.25\n"
        "b,fr,Un café.,no,22.650665150000002,35.5948757\n",
    )
    for name in benchmark.REPORTS:
        _put(bench, name, f"report {name}")
    _put(gold, benchmark.GOLD_MAP, "map")
    return bench, gold


def test_run_files_are_every_language_file_and_the_archived_predictions(snapshots):
    bench, _ = snapshots
    keys = [benchmark.run_key(path, bench) for path in benchmark.run_files(bench)]
    assert keys == [("org__fast+draft", "fr"), ("org__plain", "fr"), ("archive-v1", "fr")]


def test_tables_have_a_row_per_run_and_per_prediction(snapshots):
    bench, _ = snapshots
    runs, predictions = benchmark.tables(bench)
    assert runs["path"].to_list() == [
        "fr/org__fast+draft.json",
        "fr/org__plain.json",
        "results/archive-v1/predictions/fr.json",
    ]
    assert runs["model_id"].to_list() == ["org/fast", "org/plain", "org/archived"]
    assert runs["metrics"].struct.field("confusion").struct.field("true_positive").to_list() == [1, 1, 1]
    assert predictions.height == 4
    assert predictions["extra"].to_list()[1:] == [None, None, '{"label_scores": {"no": 0.25, "yes": 0.75}}']


def test_every_run_file_is_restored_exactly(snapshots):
    bench, _ = snapshots
    runs, predictions = benchmark.tables(bench)
    for run in runs.iter_rows(named=True):
        items = predictions.filter(run=run["run"], language=run["language"])
        assert benchmark.restore(run, items) == json.loads((bench / run["path"]).read_text())


def test_check_refuses_tables_that_lost_something(snapshots):
    bench, _ = snapshots
    runs, predictions = benchmark.tables(bench)
    benchmark.check(bench, runs, predictions)
    with pytest.raises(ValueError, match=r"fr/org__plain\.json"):
        benchmark.check(bench, runs, predictions.filter(pl.col("item_id") != "b"))


def test_fold_writes_the_tables_and_copies_the_reports(snapshots, tmp_path):
    bench, gold = snapshots
    written = benchmark.fold(bench, gold, tmp_path / "out")
    folder = tmp_path / "out" / benchmark.FOLDER
    assert sorted(p.relative_to(folder).as_posix() for p in written) == [
        "items.parquet",
        "predictions.parquet",
        "reports/SNAPSHOT_STATUS.md",
        "reports/aggregates.csv",
        "reports/archive-v1/run-manifest.json",
        "reports/leaderboard.csv",
        "reports/pareto-frontier.png",
        "reports/results-and-methodology.md",
        "reports/scoring_summary.csv",
        "reports/threshold_sweep.csv",
        "reports/v3-world-distribution.png",
        "runs.parquet",
    ]
    items = pl.read_parquet(folder / "items.parquet")
    assert items["lat"].to_list() == [1.5, 22.650665150000002]
    assert items["lon"].to_list() == [-2.25, 35.5948757]
    assert "latitude" not in items.columns
    assert items.schema["item_id"] == pl.String
    assert (folder / "reports" / "leaderboard.csv").read_text() == "report leaderboard.csv"
    runs = pl.read_parquet(folder / "runs.parquet")
    predictions = pl.read_parquet(folder / "predictions.parquet")
    benchmark.check(bench, runs, predictions)


def test_run_folds_both_snapshots_at_their_pinned_revisions_into_one_pr_commit(
    snapshots, tmp_path, monkeypatch
):
    bench, gold = snapshots
    calls = []

    def snapshot(repo, rev, dest, patterns):
        calls.append(("snapshot", repo, rev, patterns))
        source = bench if repo == benchmark.BENCHMARK else gold
        shutil.copytree(source, dest, dirs_exist_ok=True)
        return dest

    monkeypatch.setattr(benchmark.hub, "snapshot", snapshot)
    monkeypatch.setattr(benchmark.hub, "add_to_pr", lambda *a: calls.append(("add", *a)))
    names = benchmark.run(26, tmp_path / "scratch")
    assert calls[:2] == [
        ("snapshot", benchmark.BENCHMARK, "abd1e83ef15299b898d756800f556919451b9fdf", ["*"]),
        ("snapshot", benchmark.GOLD, "b821a89f092a8c2ae68db21399148fec0b94e3c0", [benchmark.GOLD_MAP]),
    ]
    (_, repo, pr, files, message) = calls[2]
    assert (repo, pr) == ("NoeFlandre/GeoReSeT-Corpus", 26)
    assert sorted(files) == names
    assert "benchmarks/relevance/runs.parquet" in names
    assert all(path.is_file() for path in files.values())
    assert f"@ {benchmark.REVISIONS[benchmark.BENCHMARK][:7]} and" in message
