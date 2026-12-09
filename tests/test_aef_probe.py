"""E0 step 4: the linear and MLP probes, their selection on validation, scores and Trackio runs."""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.alphaearth.features import DEFINITIONS, FEATURE_SETS, features
from georeset_corpus_assessment.alphaearth.places import (
    PLACES_FILE,
    SELECTION_FILE,
    SPLIT_SEEDS,
    TEST,
    TRAIN,
    VALIDATION,
    split_column,
)
from georeset_corpus_assessment.alphaearth.probe import (
    ALPHAS,
    BOOTSTRAP_SEED,
    C_GRID,
    CLASS_WEIGHTS,
    CLASSIFIERS,
    COMPARISONS,
    GAP_COLUMNS,
    GAP_FILE,
    LINEAR,
    METRICS_COLUMNS,
    METRICS_FILE,
    MLP,
    PREDICTIONS_COLUMNS,
    PREDICTIONS_FILE,
    SIZES,
    SUMMARY_FILE,
    THRESHOLDS,
    TRACKIO_PROJECT,
    Context,
    Grid,
    Problem,
    decide,
    fit_linear,
    fit_mlp,
    gaps,
    run_experiment,
    run_probes,
    tune,
)
from georeset_corpus_assessment.cli import alphaearth as alphaearth_cli
from georeset_corpus_assessment.metrics import score
from test_aef_features import CLASSES, joined, places_table, write_inputs
from test_command_output import TIME

SPACE = {"GEORESET_TRACKIO": "someone/space"}
SMALL = Grid(
    feature_sets=("aef",),
    definitions=("lfm25",),
    classifiers=(LINEAR,),
    seeds=(42,),
    sizes=("1k",),
    epochs=2,
)
CONTEXT = Context(corpus_revision="rev", code_commit="code")


class FakeBackend:
    """Stands in for trackio: records each run's options and logged metrics."""

    def __init__(self) -> None:
        self.runs: list[dict[str, object]] = []
        self.logs: list[list[dict[str, float]]] = []
        self.finished = 0

    def init(self, **options: object) -> object:
        self.runs.append(options)
        self.logs.append([])
        return None

    def log(self, metrics: dict[str, float]) -> None:
        self.logs[-1].append(metrics)

    def finish(self) -> None:
        self.finished += 1


def _problem(feature_set: str = "aef", seed: int = 42) -> tuple[Problem, np.ndarray, np.ndarray]:
    """The synthetic places' train and validation, and the test's features and multi-hot gold."""
    table = joined()
    splits = table[split_column(seed)].to_numpy()
    x = features(table, feature_set, splits == TRAIN)
    gold = table["gold_l1"].to_list()
    y = np.array([[name in labels for name in CLASSES] for labels in gold])
    train, validation, test = (splits == name for name in (TRAIN, VALIDATION, TEST))
    return Problem(x[train], y[train], x[validation], y[validation]), x[test], y[test]


def _flip_test_gold(table: pl.DataFrame, seed: int = 42) -> pl.DataFrame:
    flipped = pl.when(pl.col(split_column(seed)) == TEST).then(pl.lit(["C"])).otherwise(pl.col("gold_l1"))
    return table.with_columns(flipped.alias("gold_l1"))


def test_the_top_class_is_always_predicted() -> None:
    probabilities = np.array([[0.1, 0.15, 0.05], [0.6, 0.45, 0.1], [0.2, 0.2, 0.9]])
    predicted = decide(probabilities, 0.5)
    assert predicted.tolist() == [[False, True, False], [True, False, False], [False, False, True]]
    assert decide(probabilities, 0.4)[1].tolist() == [True, True, False]


def test_the_threshold_is_tuned_on_validation() -> None:
    gold = np.array([[True, True, False], [False, False, True]])
    # 0.2 also takes the third class on the first row; 0.4 and 0.5 miss its second class.
    probabilities = np.array([[0.9, 0.35, 0.25], [0.1, 0.1, 0.8]])
    threshold, (micro, macro) = tune(gold, probabilities)
    assert threshold == 0.3
    assert (micro, macro) == (1.0, 1.0)
    assert THRESHOLDS == (0.2, 0.3, 0.4, 0.5)


def test_the_validation_scores_are_the_assessments() -> None:
    rng = np.random.default_rng(0)
    gold = rng.random((40, 4)) > 0.6
    probabilities = rng.random((40, 4))
    threshold, (micro, macro) = tune(gold, probabilities)
    predicted = decide(probabilities, threshold)

    def sets(rows: np.ndarray) -> list[frozenset[str]]:
        return [frozenset(str(column) for column in np.flatnonzero(row)) for row in rows]

    scores = score(sets(gold), sets(predicted))
    assert micro == pytest.approx(scores.micro_f1)
    assert macro == pytest.approx(scores.macro_f1)


@pytest.mark.parametrize("feature_set", ["aef", "text"])
def test_the_linear_probe_separates_separable_places(feature_set: str) -> None:
    problem, test_x, test_y = _problem(feature_set)
    choice = fit_linear(problem)
    assert choice.val_macro_f1 == 1.0
    assert set(choice.params) == {"C", "class_weight"}
    assert np.array_equal(decide(choice.model(test_x), choice.threshold), test_y)


def test_the_mlp_separates_separable_places_at_its_best_epoch() -> None:
    problem, test_x, test_y = _problem()
    choice = fit_mlp(problem, seed=42, epochs=40)
    assert choice.val_macro_f1 == 1.0
    assert set(choice.params) == {"alpha", "epoch"}
    assert 1 <= choice.params["epoch"] <= 40
    assert np.array_equal(decide(choice.model(test_x), choice.threshold), test_y)


def test_a_class_constant_in_train_gets_its_train_rate() -> None:
    problem, test_x, _ = _problem()
    always = np.ones((problem.train_y.shape[0], 1), dtype=bool)
    never = np.zeros((problem.val_y.shape[0], 1), dtype=bool)
    padded = replace(
        problem,
        train_y=np.hstack([problem.train_y, always]),
        val_y=np.hstack([problem.val_y, never]),
    )
    for choice in (fit_linear(padded), fit_mlp(padded, seed=42, epochs=2)):
        assert np.array_equal(choice.model(test_x)[:, -1], np.ones(test_x.shape[0]))


def test_the_grids_are_the_issues() -> None:
    assert C_GRID == (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    assert CLASS_WEIGHTS == (None, "balanced")
    assert ALPHAS == (1e-4, 1e-3, 1e-2)
    assert CLASSIFIERS == (LINEAR, MLP)
    assert SIZES == {"1k": 1_000, "10k": 10_000, "full": None}
    assert BOOTSTRAP_SEED == 42
    assert Grid().feature_sets == tuple(FEATURE_SETS)
    assert Grid().definitions == DEFINITIONS
    assert Grid().seeds == SPLIT_SEEDS


@pytest.mark.parametrize(
    "change",
    [
        {"feature_sets": ("aef", "sat")},
        {"definitions": ("lfm",)},
        {"classifiers": ("svm",)},
        {"sizes": ("2k",)},
        {"seeds": (7,)},
    ],
)
def test_a_grid_names_only_known_choices(change: dict[str, tuple[object, ...]]) -> None:
    with pytest.raises(ValueError, match="unknown"):
        replace(SMALL, **change)


def test_selection_never_reads_the_test_places() -> None:
    grid = replace(SMALL, classifiers=CLASSIFIERS)
    table = joined()
    honest = run_probes({"lfm25": table}, grid, CONTEXT)
    flipped = run_probes({"lfm25": _flip_test_gold(table)}, grid, CONTEXT)
    chosen = ["C", "class_weight", "alpha", "epoch", "threshold", "val_macro_f1", "val_micro_f1"]
    for ours, theirs in zip(honest, flipped, strict=True):
        assert {name: ours.row[name] for name in chosen} == {name: theirs.row[name] for name in chosen}
        assert ours.row["macro_f1"] != theirs.row["macro_f1"]


def test_a_run_scores_test_once_beside_the_most_frequent_baseline() -> None:
    table = joined()
    (outcome,) = run_probes({"lfm25": table}, SMALL, CONTEXT)
    row = outcome.row
    number = {name: value for name, value in row.items() if isinstance(value, float)}
    assert list(row) == list(METRICS_COLUMNS)
    assert (row["features"], row["classifier"], row["definition"], row["seed"], row["size"]) == (
        "aef",
        LINEAR,
        "lfm25",
        42,
        "1k",
    )
    assert (row["train_places"], row["validation_places"], row["test_places"]) == (105, 15, 30)
    assert number["macro_f1_low"] <= number["macro_f1"] <= number["macro_f1_high"]
    assert number["micro_f1_low"] <= number["micro_f1"] <= number["micro_f1_high"]
    # The most frequent training class for every test place.
    train = table.filter(pl.col(split_column(42)) == TRAIN)["gold_l1"].explode().value_counts()
    top = train.sort(["count", "gold_l1"], descending=[True, False])["gold_l1"][0]
    gold = [frozenset(labels) for labels in outcome.predictions["gold"].to_list()]
    baseline = score(gold, [frozenset({top})] * len(gold))
    assert row["baseline_macro_f1"] == pytest.approx(baseline.macro_f1)
    assert row["baseline_micro_f1"] == pytest.approx(baseline.micro_f1)
    assert number["baseline_macro_f1_low"] <= number["baseline_macro_f1_high"]
    assert row["alpha"] is None
    assert row["epoch"] is None
    assert outcome.predictions.columns == list(PREDICTIONS_COLUMNS)
    assert outcome.predictions.height == 30


def test_train_sizes_take_the_head_of_the_training_places() -> None:
    table = joined(3000)
    (small, full) = run_probes({"lfm25": table}, replace(SMALL, sizes=("1k", "full")), CONTEXT)
    assert small.row["train_places"] == 1_000
    assert full.row["train_places"] == 2_100
    assert small.row["test_places"] == full.row["test_places"] == 600


def test_gaps_pair_each_comparison_on_the_same_test_places() -> None:
    grid = replace(SMALL, feature_sets=("loc", "aef", "aef+loc", "aef+tag"))
    outcomes = run_probes({"lfm25": joined()}, grid, CONTEXT)
    table = gaps(outcomes)
    assert table.columns == list(GAP_COLUMNS)
    assert table["comparison"].to_list() == ["tag_adds", "tag_adds", "location_adds", "location_adds"]
    assert table["metric"].to_list() == ["micro_f1", "macro_f1"] * 2
    assert np.allclose(table["gap"].to_numpy(), (table["with_f1"] - table["without_f1"]).to_numpy())
    assert (table["gap_low"] <= table["gap_high"]).all()
    by_features = {outcome.run.features: outcome.row for outcome in outcomes}
    location = table.filter(pl.col("comparison") == "location_adds", pl.col("metric") == "macro_f1").row(
        0, named=True
    )
    assert location["with_f1"] == pytest.approx(by_features["aef+loc"]["macro_f1"])
    assert location["without_f1"] == pytest.approx(by_features["aef"]["macro_f1"])
    assert COMPARISONS["text_adds"] == ("aef+text", "aef")


def test_no_comparison_gives_an_empty_gap_table() -> None:
    table = gaps(run_probes({"lfm25": joined()}, SMALL, CONTEXT))
    assert table.height == 0
    assert table.columns == list(GAP_COLUMNS)


def test_each_run_is_tracked_with_its_config_grid_points_and_scores() -> None:
    backend = FakeBackend()
    grid = replace(SMALL, classifiers=CLASSIFIERS)
    context = replace(CONTEXT, environ=SPACE, backend=backend)
    run_probes({"lfm25": joined()}, grid, context)
    assert [run["name"] for run in backend.runs] == [
        "e0 aef linear lfm25 seed42 n1k",
        "e0 aef mlp lfm25 seed42 n1k",
    ]
    assert {run["project"] for run in backend.runs} == {TRACKIO_PROJECT}
    assert backend.runs[0]["config"] == {
        "features": "aef",
        "classifier": LINEAR,
        "definition": "lfm25",
        "seed": 42,
        "train_size": "1k",
        "aef_year": 2021,
        "corpus_revision": "rev",
        "code_commit": "code",
        "train_places": 105,
        "validation_places": 15,
        "test_places": 30,
    }
    linear, mlp = backend.logs
    points = {"val_macro_f1", "val_micro_f1", "fit_seconds"}
    assert [set(entry) for entry in linear[:-1]] == [{"C", "class_weight", *points}] * 12
    assert {entry["class_weight"] for entry in linear[:-1]} == {0.0, 1.0}
    epochs = [entry for entry in mlp if "loss" in entry]
    assert [entry["epoch"] for entry in epochs] == [1, 2] * 3
    assert all(set(entry) == {"alpha", "epoch", "loss", "val_macro_f1"} for entry in epochs)
    assert [set(entry) for entry in mlp if "fit_seconds" in entry] == [{"alpha", "epoch", *points}] * 3
    end = {
        *(f"test_{metric}{end}" for metric in ("macro_f1", "micro_f1") for end in ("", "_low", "_high")),
        "baseline_macro_f1",
        "baseline_micro_f1",
        "chosen_threshold",
    }
    assert set(linear[-1]) == {*end, "chosen_C", "chosen_class_weight"}
    assert set(mlp[-1]) == {*end, "chosen_alpha", "chosen_epoch"}
    assert backend.finished == 2


def test_nothing_is_tracked_unless_the_variable_is_set() -> None:
    backend = FakeBackend()
    run_probes({"lfm25": joined()}, SMALL, replace(CONTEXT, environ={}, backend=backend))
    assert backend.runs == []


def _write_root(root: Path, size: int = 150) -> None:
    places = places_table(size)
    places.write_parquet(root / PLACES_FILE)
    selection = {"revision": "corpus-rev", "rounds": ["r1"], "counts": {"polygons": 9}, "splits": {}}
    (root / SELECTION_FILE).write_text(json.dumps(selection), encoding="utf-8")
    write_inputs(root, places)


def test_the_experiment_writes_metrics_gaps_predictions_and_summary(tmp_path: Path) -> None:
    _write_root(tmp_path)
    grid = replace(SMALL, feature_sets=("aef", "aef+text"), definitions=("lfm25", "both"))
    run_experiment(tmp_path, grid, code_commit="image:abc")
    metrics = pl.read_parquet(tmp_path / METRICS_FILE)
    assert metrics.columns == list(METRICS_COLUMNS)
    assert metrics.height == 4
    gap = pl.read_parquet(tmp_path / GAP_FILE)
    assert gap.columns == list(GAP_COLUMNS)
    assert gap["definition"].to_list() == ["lfm25", "lfm25", "both", "both"]
    predictions = pl.read_parquet(tmp_path / PREDICTIONS_FILE)
    assert predictions.columns == list(PREDICTIONS_COLUMNS)
    assert predictions.height == 4 * 30
    summary = json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["corpus_revision"] == "corpus-rev"
    assert summary["rounds"] == ["r1"]
    assert summary["selection"] == {"polygons": 9}
    assert summary["aef_year"] == 2021
    assert summary["code_commit"] == "image:abc"
    assert summary["places"] == {"lfm25": 150, "both": 150}
    assert summary["runs"] == 4
    assert summary["grid"]["feature_sets"] == ["aef", "aef+text"]
    assert summary["bootstrap"] == {"resamples": 1000, "seed": BOOTSTRAP_SEED}


def test_aef_probe_runs_the_grid_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_root(tmp_path)
    monkeypatch.setenv("GEORESET_IMAGE", "registry/image:abc")
    monkeypatch.delenv("GEORESET_TRACKIO", raising=False)
    alphaearth_cli._aef_probe(
        tmp_path,
        features=["aef"],
        definition=["lfm25"],
        classifier=[LINEAR],
        seed=[43],
        size=["1k"],
        epochs=2,
    )
    metrics = pl.read_parquet(tmp_path / METRICS_FILE)
    assert metrics.select("features", "classifier", "definition", "seed", "size").rows() == [
        ("aef", LINEAR, "lfm25", 43, "1k")
    ]
    assert (
        json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))["code_commit"]
        == "registry/image:abc"
    )
    lines = [re.sub(f"^{TIME} ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == "lfm25: 150 places"
    assert lines[1].startswith("e0 aef linear lfm25 seed43 n1k: test macro F1 ")


def test_aef_probe_runs_every_choice_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Grid] = []
    monkeypatch.setattr(alphaearth_cli, "run_experiment", lambda _root, grid, **_: asked.append(grid))
    alphaearth_cli._aef_probe(tmp_path)
    assert asked == [Grid()]
