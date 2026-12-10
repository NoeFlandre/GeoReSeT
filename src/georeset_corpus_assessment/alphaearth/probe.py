"""E0 step 4: linear and MLP probes of the EUNIS level-1 habitats, chosen on validation, scored on test.

A run is one point of the grid (``Grid``): a feature set (``features.FEATURE_SETS``), a relevance
definition, a classifier, a split seed and a train size. Its places are those with both vectors under
the definition (``features.run_table``); the split seed's training places are cut to the first
``SIZES[size]`` (sample order, so balanced across cells), validation and test are kept whole.

Classifiers, on 13 multi-label targets (one per level-1 class present in the run):

- ``linear``: scikit-learn one-vs-rest ``LogisticRegression`` (lbfgs), grid ``C_GRID`` x
  ``CLASS_WEIGHTS``;
- ``mlp``: scikit-learn ``MLPClassifier``, one hidden layer of ``HIDDEN`` (ReLU, Adam), ``epochs``
  passes, keeping the epoch of best validation macro F1; grid ``ALPHAS``.

A class is predicted when its probability reaches the threshold, one of ``THRESHOLDS`` tuned on
validation; the most probable class is always predicted. A class that never varies in train keeps its
training rate as probability. The grid point (with its threshold, and epoch) of best **validation
macro F1** is chosen; the test places are scored once, by the chosen model only. Every test score is
the Assessment's (``metrics.score``), with its 95% percentile bootstrap interval (``metrics.bootstrap_f1``,
seed ``BOOTSTRAP_SEED``), beside the most-frequent baseline (every test place given the most frequent
class of train).

Each run is one Trackio run of ``TRACKIO_PROJECT`` (``georeset_common.tracking``: nothing is logged
unless ``GEORESET_TRACKIO`` is set), named ``e0 <features> <classifier> <definition> seed<s> n<size>``.

Outputs, in the run root, read by the report step:

- ``metrics.parquet`` (``METRICS_SCHEMA``), one row per run: the run's key (``features``,
  ``classifier``, ``definition``, ``seed``, ``size`` as ``1k``, ``10k`` or ``full``); ``train_places``,
  ``validation_places``, ``test_places``; test ``macro_f1`` and ``micro_f1`` with ``_low`` and
  ``_high`` (95% bootstrap); the same for the baseline (``baseline_macro_f1``, ...); the chosen grid
  point's ``val_macro_f1``, ``val_micro_f1`` and ``threshold``; its hyperparameters ``C``,
  ``class_weight`` (1 for balanced, 0 for none) for the linear probe, ``alpha`` and ``epoch`` for the
  MLP (null for the other classifier).
- ``gap.parquet`` (``GAP_SCHEMA``), two rows (``metric`` ``micro_f1`` then ``macro_f1``) per
  comparison of ``COMPARISONS`` (``text_adds`` = aef+text - aef, ``text64_adds``, ``tag_adds``,
  ``location_adds``) whose two feature sets both ran, per classifier, definition, seed and size:
  ``with_features``, ``without_features``, ``test_places``, ``with_f1``, ``without_f1``, ``gap``
  (with - without) and its 95% paired bootstrap interval ``gap_low``, ``gap_high``
  (``location.paired_bootstrap``, the same resamples of the same test places for both).
- ``predictions.parquet`` (``PREDICTIONS_COLUMNS``), one row per run and test place: the run's key,
  ``polygon_id``, ``gold`` and ``predicted`` (lists of level-1 classes), ``n_sentences``,
  ``n_pixels``, ``coherence``, ``area_m2``.
- ``summary.json``: ``corpus_revision``, ``rounds``, ``selection`` (places per selection rule) and
  ``splits`` from ``places.json``; ``aef_year``, ``code_commit`` (the job's container image, tagged
  with its commit), ``places`` per definition, the ``grid``, ``runs`` and ``bootstrap`` settings.
"""

from __future__ import annotations

import copy
import json
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from georeset_common.log import say
from georeset_common.tracking import tracked, untracked
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier

from georeset_corpus_assessment.alphaearth.features import (
    AEF_YEAR,
    DEFINITIONS,
    FEATURE_SETS,
    Features,
    read_aef,
    read_text,
    run_table,
)
from georeset_corpus_assessment.alphaearth.places import (
    PLACES_FILE,
    SELECTION_FILE,
    SPLIT_SEEDS,
    SPLITS,
    TEST,
    TRAIN,
    VALIDATION,
    split_column,
)
from georeset_corpus_assessment.location import METRICS, paired_bootstrap
from georeset_corpus_assessment.metrics import RESAMPLES, bootstrap_f1, label_counts, score, weighted_f1

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from georeset_common.tracking import Backend, Log
    from numpy.typing import NDArray

LINEAR, MLP = "linear", "mlp"
CLASSIFIERS = (LINEAR, MLP)
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
CLASS_WEIGHTS = (None, "balanced")
MAX_ITER = 1000
ALPHAS = (1e-4, 1e-3, 1e-2)
HIDDEN = 256
EPOCHS = 30
THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
# Training places per run, by name; None keeps them all.
SIZES: dict[str, int | None] = {"1k": 1_000, "10k": 10_000, "full": None}
BOOTSTRAP_SEED = 42
TRACKIO_PROJECT = "GeoReSeT-AlphaEarth"
# What each feature set adds to the AlphaEarth vectors: (with, without).
COMPARISONS = {
    "text_adds": ("aef+text", "aef"),
    "text64_adds": ("aef+text64", "aef"),
    "tag_adds": ("aef+tag", "aef"),
    "location_adds": ("aef+loc", "aef"),
}

METRICS_FILE = "metrics.parquet"
GAP_FILE = "gap.parquet"
PREDICTIONS_FILE = "predictions.parquet"
SUMMARY_FILE = "summary.json"

PARAMS = ("C", "class_weight", "alpha", "epoch")
TEST_SCORES = tuple(f"{metric}{end}" for metric in ("macro_f1", "micro_f1") for end in ("", "_low", "_high"))
KEY_SCHEMA = {
    "features": pl.String,
    "classifier": pl.String,
    "definition": pl.String,
    "seed": pl.Int64,
    "size": pl.String,
}
METRICS_SCHEMA = {
    **KEY_SCHEMA,
    **dict.fromkeys(("train_places", "validation_places", "test_places"), pl.Int64),
    **dict.fromkeys((*TEST_SCORES, *(f"baseline_{name}" for name in TEST_SCORES)), pl.Float64),
    **dict.fromkeys(("val_macro_f1", "val_micro_f1", "threshold", "C", "class_weight", "alpha"), pl.Float64),
    "epoch": pl.Int64,
}
METRICS_COLUMNS = tuple(METRICS_SCHEMA)
GAP_SCHEMA = {
    "comparison": pl.String,
    "with_features": pl.String,
    "without_features": pl.String,
    **{name: dtype for name, dtype in KEY_SCHEMA.items() if name != "features"},
    "test_places": pl.Int64,
    "metric": pl.String,
    **dict.fromkeys(("with_f1", "without_f1", "gap", "gap_low", "gap_high"), pl.Float64),
}
GAP_COLUMNS = tuple(GAP_SCHEMA)
PLACE_COLUMNS = ("polygon_id", "gold", "predicted", "n_sentences", "n_pixels", "coherence", "area_m2")
PREDICTIONS_COLUMNS = (*KEY_SCHEMA, *PLACE_COLUMNS)


@dataclass(frozen=True)
class Grid:
    """The runs to make: every combination of these choices."""

    feature_sets: tuple[str, ...] = tuple(FEATURE_SETS)
    definitions: tuple[str, ...] = DEFINITIONS
    classifiers: tuple[str, ...] = CLASSIFIERS
    seeds: tuple[int, ...] = SPLIT_SEEDS
    sizes: tuple[str, ...] = tuple(SIZES)
    epochs: int = EPOCHS

    def __post_init__(self) -> None:
        """Refuse a choice the experiment does not define."""
        known: list[tuple[Iterable[object], Iterable[object]]] = [
            (self.feature_sets, FEATURE_SETS),
            (self.definitions, DEFINITIONS),
            (self.classifiers, CLASSIFIERS),
            (self.seeds, SPLIT_SEEDS),
            (self.sizes, SIZES),
        ]
        unknown = [choice for chosen, choices in known for choice in chosen if choice not in set(choices)]
        if unknown:
            raise ValueError(f"unknown grid choices: {unknown}")


@dataclass(frozen=True)
class Context:
    """What every run's Trackio config names beside its grid point, and where Trackio is."""

    corpus_revision: str
    code_commit: str
    environ: Mapping[str, str] | None = None
    backend: Backend | None = None


@dataclass(frozen=True)
class Problem:
    """Training and validation features, and their multi-hot gold (places, classes)."""

    train_x: NDArray
    train_y: NDArray[np.bool_]
    val_x: NDArray
    val_y: NDArray[np.bool_]


@dataclass(frozen=True)
class Choice:
    """A fitted grid point: its hyperparameters, tuned threshold, validation scores and model."""

    params: dict[str, float]
    threshold: float
    val_micro_f1: float
    val_macro_f1: float
    model: Callable[[NDArray], NDArray[np.float64]]


@dataclass(frozen=True)
class _Padded:
    """A model of the classes that vary in train; every other class keeps its training rate."""

    estimator: Any
    columns: NDArray[np.intp]
    rates: NDArray[np.float64]

    def __call__(self, x: NDArray) -> NDArray[np.float64]:
        probabilities = np.tile(self.rates, (x.shape[0], 1))
        probabilities[:, self.columns] = self.estimator.predict_proba(x)
        return probabilities


@dataclass(frozen=True)
class Run:
    """One run's key."""

    features: str
    classifier: str
    definition: str
    seed: int
    size: str

    @property
    def name(self) -> str:
        """Return the run's Trackio name."""
        return f"e0 {self.features} {self.classifier} {self.definition} seed{self.seed} n{self.size}"


@dataclass(frozen=True)
class Split:
    """A run table cut by one seed's split and train size: train rows, then validation, then test."""

    definition: str
    seed: int
    size: str
    table: pl.DataFrame
    classes: tuple[str, ...]
    gold: NDArray[np.bool_] = field(repr=False)

    def mask(self, name: str) -> NDArray[np.bool_]:
        """Return which rows are in the split ``name``."""
        return (self.table["split"] == name).to_numpy()

    def label_sets(self, predicted: NDArray[np.bool_]) -> list[frozenset[str]]:
        """Return the classes of each row of a multi-hot matrix."""
        names = np.array(self.classes)
        return [frozenset(names[row].tolist()) for row in predicted]


@dataclass(frozen=True)
class Outcome:
    """One run's metrics row and test predictions."""

    run: Run
    row: dict[str, object]
    predictions: pl.DataFrame


def decide(probabilities: NDArray[np.float64], threshold: float) -> NDArray[np.bool_]:
    """Predict every class whose probability reaches ``threshold``, and always the most probable."""
    predicted = probabilities >= threshold
    predicted[np.arange(probabilities.shape[0]), probabilities.argmax(axis=1)] = True
    return predicted


def f1_scores(gold: NDArray[np.bool_], predicted: NDArray[np.bool_]) -> tuple[float, float]:
    """Return the micro and macro F1 of multi-hot predictions, as ``metrics.score`` counts them."""
    counts = np.stack([gold & predicted, predicted & ~gold, gold & ~predicted], axis=1).astype(np.float32)
    micro, macro = weighted_f1(counts, np.ones((1, gold.shape[0]), dtype=np.float32))[0]
    return float(micro), float(macro)


def tune(gold: NDArray[np.bool_], probabilities: NDArray[np.float64]) -> tuple[float, tuple[float, float]]:
    """Return the threshold of best macro F1 on these places (the lowest on a tie) and its scores."""
    scored = [(threshold, f1_scores(gold, decide(probabilities, threshold))) for threshold in THRESHOLDS]
    return max(scored, key=lambda pair: pair[1][1])


def _choose(params: dict[str, float], model: _Padded, problem: Problem) -> Choice:
    threshold, (micro, macro) = tune(problem.val_y, model(problem.val_x))
    return Choice(params, threshold, micro, macro, model)


def _best(choices: Iterable[Choice]) -> Choice:
    """Return the choice of best validation macro F1, the first one on a tie."""
    return max(choices, key=lambda choice: choice.val_macro_f1)


def _validation(choice: Choice) -> dict[str, float]:
    return {"val_macro_f1": choice.val_macro_f1, "val_micro_f1": choice.val_micro_f1}


def _varying(train_y: NDArray[np.bool_]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the classes that vary in train, and every class's training rate."""
    rates = train_y.mean(axis=0)
    return np.flatnonzero((rates > 0) & (rates < 1)), rates


def fit_linear(problem: Problem, log: Log = untracked) -> Choice:
    """Fit the one-vs-rest logistic regression at every grid point; return the best on validation."""
    return _best(_linear_point(problem, c, weight, log) for c in C_GRID for weight in CLASS_WEIGHTS)


def _linear_point(problem: Problem, c: float, weight: str | None, log: Log) -> Choice:
    columns, rates = _varying(problem.train_y)
    # scikit-learn's alpha is 1 / C; a grid point that stops at MAX_ITER is still scored on validation.
    estimator = OneVsRestClassifier(LogisticRegression(alpha=1 / c, class_weight=weight, max_iter=MAX_ITER))
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(problem.train_x, problem.train_y[:, columns])
    seconds = time.perf_counter() - start
    choice = _choose(
        {"C": c, "class_weight": float(weight is not None)}, _Padded(estimator, columns, rates), problem
    )
    log({**choice.params, **_validation(choice), "fit_seconds": seconds})
    return choice


def fit_mlp(problem: Problem, seed: int, epochs: int = EPOCHS, log: Log = untracked) -> Choice:
    """Fit the MLP at every grid point, each at its best epoch; return the best on validation."""
    return _best(_mlp_point(problem, alpha, seed, epochs, log) for alpha in ALPHAS)


def _mlp_point(problem: Problem, alpha: float, seed: int, epochs: int, log: Log) -> Choice:
    start = time.perf_counter()
    best = _best(_mlp_epochs(problem, alpha, seed, epochs, log))
    log({**best.params, **_validation(best), "fit_seconds": time.perf_counter() - start})
    return best


def _mlp_epochs(problem: Problem, alpha: float, seed: int, epochs: int, log: Log) -> Iterator[Choice]:
    """Yield the model after each epoch (a copy), tuned and scored on validation."""
    columns, rates = _varying(problem.train_y)
    targets = problem.train_y[:, columns]
    estimator = MLPClassifier(hidden_layer_sizes=(HIDDEN,), alpha=alpha, random_state=seed)
    for epoch in range(1, epochs + 1):
        estimator.partial_fit(problem.train_x, targets, classes=np.arange(columns.size))
        model = _Padded(copy.deepcopy(estimator), columns, rates)
        choice = _choose({"alpha": alpha, "epoch": epoch}, model, problem)
        log({"alpha": alpha, "epoch": epoch, "loss": estimator.loss_, "val_macro_f1": choice.val_macro_f1})
        yield choice


def _fit(classifier: str, problem: Problem, seed: int, epochs: int, log: Log) -> Choice:
    if classifier == LINEAR:
        return fit_linear(problem, log)
    return fit_mlp(problem, seed, epochs, log)


def cut(table: pl.DataFrame, definition: str, seed: int, size: str) -> Split:
    """Return the run table's places under ``seed``'s split, train cut to its first ``SIZES[size]``."""
    column = pl.col(split_column(seed))
    train = table.filter(column == TRAIN)
    parts = [
        train.head(SIZES[size] or train.height),
        *(table.filter(column == name) for name in (VALIDATION, TEST)),
    ]
    places = pl.concat(parts).with_columns(column.alias("split"))
    return Split(definition, seed, size, places, *_multi_hot(places["gold_l1"].to_list()))


def _multi_hot(golds: list[list[str]]) -> tuple[tuple[str, ...], NDArray[np.bool_]]:
    """Return the classes of the places' gold (by name), and each place's gold as a row of booleans."""
    classes = tuple(sorted({name for gold in golds for name in gold}))
    return classes, np.array([[name in labels for name in classes] for labels in golds], dtype=bool)


def _scores(
    gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]], prefix: str = ""
) -> dict[str, float]:
    """Return the micro and macro F1, each with its 95% bootstrap interval, names led by ``prefix``."""
    point = score(gold, predicted)
    micro, macro = bootstrap_f1(gold, predicted, seed=BOOTSTRAP_SEED)
    values = (point.macro_f1, macro.low, macro.high, point.micro_f1, micro.low, micro.high)
    return {f"{prefix}{name}": value for name, value in zip(TEST_SCORES, values, strict=True)}


def _test_gold(split: Split) -> list[frozenset[str]]:
    return split.label_sets(split.gold[split.mask(TEST)])


def baseline(split: Split) -> dict[str, float]:
    """Return the scores of the most frequent class of train (the first by name on a tie) for every place."""
    top = split.classes[int(split.gold[split.mask(TRAIN)].sum(axis=0).argmax())]
    gold = _test_gold(split)
    return _scores(gold, [frozenset({top})] * len(gold), "baseline_")


def run_probes(tables: Mapping[str, pl.DataFrame], grid: Grid, context: Context) -> list[Outcome]:
    """Make every run of ``grid`` on the run table of each definition; return them in grid order."""
    outcomes: list[Outcome] = []
    for definition, table in tables.items():
        say(f"{definition}: {table.height:,} places")
        splits = (cut(table, definition, seed, size) for seed, size in product(grid.seeds, grid.sizes))
        outcomes += [outcome for split in splits for outcome in _split_runs(split, grid, context)]
    return outcomes


def _split_runs(split: Split, grid: Grid, context: Context) -> list[Outcome]:
    scores = baseline(split)
    built = Features(split.table, split.mask(TRAIN))
    return [
        outcome
        for name in grid.feature_sets
        for outcome in _feature_runs(split, built(name), name, scores, grid=grid, context=context)
    ]


def _feature_runs(
    split: Split, x: NDArray, feature_set: str, scores: dict[str, float], *, grid: Grid, context: Context
) -> list[Outcome]:
    runs = (
        Run(feature_set, classifier, split.definition, split.seed, split.size)
        for classifier in grid.classifiers
    )
    return [probe(run, split, x, scores, epochs=grid.epochs, context=context) for run in runs]


def probe(
    run: Run, split: Split, x: NDArray, scores: dict[str, float], *, epochs: int, context: Context
) -> Outcome:
    """Fit and select the run's probe on train and validation, then score it once on test."""
    train, validation, test = (split.mask(name) for name in SPLITS)
    problem = Problem(x[train], split.gold[train], x[validation], split.gold[validation])
    config = _config(run, split, context)
    with tracked(TRACKIO_PROJECT, run.name, config, environ=context.environ, backend=context.backend) as log:
        choice = _fit(run.classifier, problem, run.seed, epochs, log)
        predicted = split.label_sets(decide(choice.model(x[test]), choice.threshold))
        tested = _scores(_test_gold(split), predicted)
        log(_final(tested, scores, choice))
    say(f"{run.name}: test macro F1 {tested['macro_f1']:.3f}, micro F1 {tested['micro_f1']:.3f}")
    return _outcome(run, split, choice, predicted, {**tested, **scores})


def _places(split: Split) -> dict[str, int]:
    return {f"{name}_places": int(split.mask(name).sum()) for name in SPLITS}


def _config(run: Run, split: Split, context: Context) -> dict[str, object]:
    key = {name: value for name, value in asdict(run).items() if name != "size"}
    return {
        **key,
        "train_size": run.size,
        "aef_year": AEF_YEAR,
        "corpus_revision": context.corpus_revision,
        "code_commit": context.code_commit,
        **_places(split),
    }


def _outcome(
    run: Run, split: Split, choice: Choice, predicted: list[frozenset[str]], scores: dict[str, float]
) -> Outcome:
    row: dict[str, object] = {
        **asdict(run),
        **_places(split),
        **scores,
        **_validation(choice),
        "threshold": choice.threshold,
        **{name: choice.params.get(name) for name in PARAMS},
    }
    test = split.table.filter(pl.col("split") == TEST)
    answers = pl.Series("predicted", [sorted(classes) for classes in predicted], dtype=pl.List(pl.String))
    predictions = test.select(
        *(pl.lit(value, dtype=KEY_SCHEMA[name]).alias(name) for name, value in asdict(run).items()),
        "polygon_id",
        pl.col("gold_l1").alias("gold"),
        answers,
        *PLACE_COLUMNS[3:],
    )
    return Outcome(run, {name: row[name] for name in METRICS_COLUMNS}, predictions)


def _final(tested: dict[str, float], baselines: dict[str, float], choice: Choice) -> dict[str, float]:
    """Return what Trackio logs at the end of a run: test scores, baselines, the chosen grid point."""
    return {
        **{f"test_{name}": value for name, value in tested.items()},
        **{name: baselines[name] for name in ("baseline_macro_f1", "baseline_micro_f1")},
        "chosen_threshold": choice.threshold,
        **{f"chosen_{name}": value for name, value in choice.params.items()},
    }


def gaps(outcomes: Sequence[Outcome]) -> pl.DataFrame:
    """Return what each comparison adds (``COMPARISONS``), paired on the same test places, per run."""
    rows = [row for name, ours, theirs in _pairs(outcomes) for row in _gap_rows(name, ours, theirs)]
    return pl.DataFrame(rows, schema=GAP_SCHEMA).select(GAP_COLUMNS)


def _pairs(outcomes: Sequence[Outcome]) -> list[tuple[str, Outcome, Outcome]]:
    """Return each comparison's runs with the feature set and their partner without it, same otherwise."""
    index = {outcome.run: outcome for outcome in outcomes}
    return [
        (name, outcome, index[partner])
        for name, outcome, partner in _candidates(outcomes)
        if partner in index
    ]


def _candidates(outcomes: Sequence[Outcome]) -> list[tuple[str, Outcome, Run]]:
    """Return each comparison's runs with the feature set, and the key of the run without it."""
    return [
        (name, outcome, replace(outcome.run, features=without))
        for name, (with_, without) in COMPARISONS.items()
        for outcome in outcomes
        if outcome.run.features == with_
    ]


def _sets(column: pl.Series) -> list[frozenset[str]]:
    return [frozenset(labels) for labels in column.to_list()]


def _gap_rows(name: str, ours: Outcome, theirs: Outcome) -> list[dict[str, object]]:
    gold = _sets(ours.predictions["gold"])
    point, low, high = paired_bootstrap(
        label_counts(gold, _sets(ours.predictions["predicted"])),
        label_counts(gold, _sets(theirs.predictions["predicted"])),
        seed=BOOTSTRAP_SEED,
    )
    key = {key: value for key, value in asdict(ours.run).items() if key != "features"}
    common = {"comparison": name, "with_features": ours.run.features, "without_features": theirs.run.features}
    return [
        {
            **common,
            **key,
            "test_places": len(gold),
            "metric": metric,
            "with_f1": float(point[0, column]),
            "without_f1": float(point[1, column]),
            "gap": float(point[0, column] - point[1, column]),
            "gap_low": float(low[column]),
            "gap_high": float(high[column]),
        }
        for column, metric in enumerate(METRICS)
    ]


def summarize(
    selection: Mapping[str, Any], grid: Grid, tables: Mapping[str, pl.DataFrame], runs: int, code_commit: str
) -> dict[str, object]:
    """Return ``summary.json``: what the runs read, the grid and how many runs were made."""
    return {
        "corpus_revision": selection["revision"],
        "rounds": selection["rounds"],
        "selection": selection["counts"],
        "splits": selection["splits"],
        "aef_year": AEF_YEAR,
        "code_commit": code_commit,
        "places": {definition: table.height for definition, table in tables.items()},
        "grid": asdict(grid),
        "runs": runs,
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
    }


def write_results(root: Path, outcomes: Sequence[Outcome], summary: Mapping[str, object]) -> None:
    """Write ``metrics.parquet``, ``gap.parquet``, ``predictions.parquet`` and ``summary.json``."""
    pl.DataFrame([outcome.row for outcome in outcomes], schema=METRICS_SCHEMA).write_parquet(
        root / METRICS_FILE
    )
    gaps(outcomes).write_parquet(root / GAP_FILE)
    predictions = pl.concat([outcome.predictions for outcome in outcomes]).select(PREDICTIONS_COLUMNS)
    predictions.write_parquet(root / PREDICTIONS_FILE)
    (root / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def run_experiment(
    root: Path,
    grid: Grid,
    *,
    code_commit: str,
    environ: Mapping[str, str] | None = None,
    backend: Backend | None = None,
) -> None:
    """Make every run of ``grid`` from the files of steps 1 to 3 in ``root``, and write the results there."""
    selection = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))
    places = pl.read_parquet(root / PLACES_FILE)
    aef = read_aef(root)
    tables = {
        definition: run_table(places, aef, read_text(root, definition)) for definition in grid.definitions
    }
    outcomes = run_probes(tables, grid, Context(selection["revision"], code_commit, environ, backend))
    write_results(root, outcomes, summarize(selection, grid, tables, len(outcomes), code_commit))
