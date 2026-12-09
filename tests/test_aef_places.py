"""E0 step 1: the places kept, their level-1 gold, their sample and their region splits."""

import fnmatch
import json
import re
from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.alphaearth.places import (
    COLUMNS,
    MAX_AREA_M2,
    PLACES_FILE,
    ROUNDS,
    RULES,
    SAMPLE_SEED,
    SELECTION_FILE,
    SPLIT_SEEDS,
    TEST,
    TRAIN,
    VALIDATION,
    VALIDATION_SHARE,
    Corpus,
    corpus_patterns,
    english_sentences,
    read_corpus,
    relevant_ids,
    sample_places,
    select_places,
    split_column,
    split_counts,
    split_regions,
    with_gold,
    with_splits,
    within_area,
)
from georeset_corpus_assessment.cli import alphaearth as alphaearth_cli
from georeset_corpus_assessment.identifiers import Cell
from georeset_corpus_assessment.knn import TEST_SHARE, choose_test_area, with_parent
from georeset_corpus_assessment.legend import Legend, load_legend
from georeset_corpus_assessment.pool import add_cells
from test_command_output import TIME

NODATA_CODE = 9999


@pytest.fixture
def e0_legend_table(legend_table: pl.DataFrame) -> pl.DataFrame:
    """The shared test legend, plus a forest tree (T > T1 > T11) and the map's NODATA class."""

    def row(code: int, *path: str) -> dict[str, object]:
        levels = [*path, None, None][:3]
        return {
            "Code": code,
            **{f"EUNIS{level + 1}": levels[level] for level in range(3)},
            **{f"EUNIS{level + 1}_name": levels[level] for level in range(3)},
        }

    extra = pl.DataFrame(
        [row(2000, "T"), row(2100, "T", "T1"), row(2110, "T", "T1", "T11"), row(NODATA_CODE, "NODATA")],
        schema=legend_table.schema,
    )
    return pl.concat([legend_table, extra])


@pytest.fixture
def e0_legend(e0_legend_table: pl.DataFrame) -> Legend:
    return load_legend(e0_legend_table)


def _labels(rows: dict[str, tuple[list[int], list[float]] | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "polygon_id": list(rows),
            "eunis_code": [None if row is None else row[0] for row in rows.values()],
            "eunis_shares": [None if row is None else row[1] for row in rows.values()],
        },
        schema={
            "polygon_id": pl.String,
            "eunis_code": pl.List(pl.UInt16),
            "eunis_shares": pl.List(pl.Float64),
        },
    )


def _gold(labels: pl.DataFrame, legend: Legend) -> dict[str, list[str]]:
    places = labels.select("polygon_id")
    found = with_gold(places, labels, legend)
    return dict(zip(found["polygon_id"].to_list(), found["gold_l1"].to_list(), strict=True))


# --- Rule 1: the EUNIS gold, level 1 -----------------------------------------------------------------


def test_gold_keeps_the_classes_at_a_tenth_of_the_polygon_or_more(e0_legend: Legend) -> None:
    labels = _labels({"p": ([1101, 0, 2110], [0.5, 0.09, 0.41])})
    assert _gold(labels, e0_legend) == {"p": ["MA2", "T"]}


def test_gold_never_keeps_nodata(e0_legend: Legend) -> None:
    labels = _labels(
        {
            "mixed": ([NODATA_CODE, 1101], [0.6, 0.4]),
            "only_nodata": ([NODATA_CODE, 0], [0.95, 0.05]),
        }
    )
    assert _gold(labels, e0_legend) == {"mixed": ["MA2"]}


def test_gold_rolls_fine_codes_up_to_level_one(e0_legend: Legend) -> None:
    labels = _labels({"p": ([1101, 1200, 2100], [0.4, 0.3, 0.3])})
    assert _gold(labels, e0_legend) == {"p": ["MA2", "T"]}


def test_polygons_without_a_label_have_no_gold(e0_legend: Legend) -> None:
    labels = _labels({"unlabelled": None, "labelled": ([0], [1.0])})
    assert _gold(labels, e0_legend) == {"labelled": ["URBAN"]}


def test_gold_is_a_list_of_strings(e0_legend: Legend) -> None:
    found = with_gold(pl.DataFrame({"polygon_id": ["p"]}), _labels({"p": ([0], [1.0])}), e0_legend)
    assert found.schema["gold_l1"] == pl.List(pl.String)


# --- Rule 2: a relevant English sentence of this polygon only -----------------------------------------


def _decisions(decisions: dict[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {"id": list(decisions), "decision": list(decisions.values())},
        schema={"id": pl.String, "decision": pl.String},
    )


def test_a_sentence_is_relevant_when_either_round_says_yes() -> None:
    lfm = _decisions({"a": "yes", "b": "no", "c": "failed", "d": "no"})
    gemma = _decisions({"a": "yes", "b": "yes", "c": "no", "d": "failed"})
    assert sorted(relevant_ids([lfm, gemma])["id"].to_list()) == ["a", "b"]


def _sentences(rows: list[tuple[str, list[str], str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [row[0] for row in rows],
            "polygon_ids": [row[1] for row in rows],
            "translation": [row[2] for row in rows],
        }
    )


def test_a_sentence_linked_to_two_polygons_gives_neither_a_sentence() -> None:
    sentences = _sentences([("s1", ["a", "b"], "original"), ("s2", ["c"], "original")])
    kept = english_sentences(sentences, pl.DataFrame({"id": ["s1", "s2"]}))
    assert kept["polygon_id"].to_list() == ["c"]


def test_only_original_and_nllb_english_count() -> None:
    sentences = _sentences(
        [
            ("s1", ["a"], "original"),
            ("s2", ["b"], "nllb"),
            ("s3", ["c"], "unsupported"),
            ("s4", ["d"], "unsplit"),
        ]
    )
    kept = english_sentences(sentences, pl.DataFrame({"id": ["s1", "s2", "s3", "s4"]}))
    assert kept.columns == ["id", "polygon_id", "translation"]
    assert kept.sort("id").rows() == [("s1", "a", "original"), ("s2", "b", "nllb")]


def test_only_relevant_sentences_count() -> None:
    sentences = _sentences([("s1", ["a"], "original"), ("s2", ["b"], "original")])
    kept = english_sentences(sentences, pl.DataFrame({"id": ["s2"]}))
    assert kept["polygon_id"].to_list() == ["b"]


# --- Rule 3: the area -----------------------------------------------------------------------------------


def test_area_keeps_100_km2_and_drops_more_or_unknown() -> None:
    places = pl.DataFrame(
        {
            "polygon_id": ["edge", "over", "small", "unknown"],
            "area_m2": [MAX_AREA_M2, MAX_AREA_M2 + 1, 5.0, None],
        }
    )
    assert within_area(places)["polygon_id"].to_list() == ["edge", "small"]
    assert MAX_AREA_M2 == 100 * 1_000_000


# --- Rule 4: the sample, round-robin over H3 cells -----------------------------------------------------


def _cells(count: int, per_cell: int) -> pl.DataFrame:
    """``count`` cells across Europe, ``per_cell`` places in each."""
    rows = [
        {"polygon_id": f"p{cell}-{index}", "lat": 40.0 + 2 * (cell % 10), "lon": -5.0 + 3 * (cell // 10)}
        for cell in range(count)
        for index in range(per_cell)
    ]
    return add_cells(pl.DataFrame(rows))


def test_the_sample_is_stable_for_a_seed() -> None:
    places = _cells(12, 3)
    first = sample_places(places, 20, SAMPLE_SEED)["polygon_id"].to_list()
    again = sample_places(places.reverse(), 20, SAMPLE_SEED)["polygon_id"].to_list()
    assert first == again
    assert sample_places(places, 20, SAMPLE_SEED + 1)["polygon_id"].to_list() != first


def test_the_sample_takes_one_place_per_cell_per_round() -> None:
    places = _cells(12, 3)
    sample = sample_places(places, 12, SAMPLE_SEED)
    assert sorted(sample["cell"].to_list()) == sorted(places["cell"].unique().to_list())
    assert sample_places(places, 24, SAMPLE_SEED)["cell"].value_counts()["count"].to_list() == [2] * 12


def test_the_sample_is_a_prefix_of_the_order_and_keeps_its_columns() -> None:
    places = _cells(5, 2)
    whole = sample_places(places, 100, SAMPLE_SEED)
    assert whole.height == places.height
    assert whole.columns == places.columns
    assert sample_places(places, 4, SAMPLE_SEED).rows() == whole.head(4).rows()


def test_the_sample_seed_is_the_assessments() -> None:
    assert SAMPLE_SEED == settings.SEED == 42
    assert SPLIT_SEEDS == (42, 43, 44)


# --- Rule 5: the region splits -------------------------------------------------------------------------


def _parents(count: int) -> list[Cell]:
    return [Cell(parent) for parent in with_parent(_cells(count, 1))["parent"].unique().to_list()]


def test_train_validation_and_test_regions_are_disjoint_and_cover_every_parent() -> None:
    parents = _parents(60)
    for seed in SPLIT_SEEDS:
        regions = split_regions(parents, seed)
        assert set(regions) == {TRAIN, VALIDATION, TEST}
        assert not regions[TRAIN] & regions[VALIDATION]
        assert not regions[TRAIN] & regions[TEST]
        assert not regions[VALIDATION] & regions[TEST]
        assert regions[TRAIN] | regions[VALIDATION] | regions[TEST] == set(parents)


def test_test_regions_are_the_assessments_and_validation_a_share_of_the_rest() -> None:
    parents = _parents(60)
    regions = split_regions(parents, 42)
    assert regions[TEST] == choose_test_area(parents, 42, TEST_SHARE)
    rest = set(parents) - regions[TEST]
    assert regions[VALIDATION] == choose_test_area(rest, 42, VALIDATION_SHARE)
    assert len(regions[VALIDATION]) == round(len(rest) * VALIDATION_SHARE) > 0


def test_every_place_has_one_split_per_seed_from_its_parent() -> None:
    places = with_parent(_cells(60, 2))
    split = with_splits(places)
    assert [split_column(seed) for seed in SPLIT_SEEDS] == ["split_42", "split_43", "split_44"]
    for seed in SPLIT_SEEDS:
        regions = split_regions([Cell(parent) for parent in places["parent"].to_list()], seed)
        for parent, name in split.select("parent", split_column(seed)).iter_rows():
            assert parent in regions[name]
    assert split["split_42"].to_list() != split["split_43"].to_list()


def test_split_counts_count_the_places_of_each_split_per_seed() -> None:
    places = pl.DataFrame({"split_42": ["train", "test", "train"], "split_43": ["validation"] * 3})
    assert split_counts(places, (42, 43)) == {
        42: {TRAIN: 2, VALIDATION: 0, TEST: 1},
        43: {TRAIN: 0, VALIDATION: 3, TEST: 0},
    }


# --- The whole selection -------------------------------------------------------------------------------


def _corpus() -> Corpus:
    """Ten polygons in ten cells; each of the first four fails one rule, in order."""
    ids = [f"p{index}" for index in range(10)]
    shapes = pl.DataFrame(
        {
            "polygon_id": ids,
            "osm_tag": [f"natural=tag{index}" for index in range(10)],
            "lat": [40.0 + 2 * index for index in range(10)],
            "lon": [-5.0 + 3 * index for index in range(10)],
            "area_m2": [1e3, 1e3, 1e3, MAX_AREA_M2 + 1, *[1e6] * 6],
        }
    )
    labels = _labels(
        {
            "p0": None,  # rule 1: no label
            "p1": ([NODATA_CODE], [1.0]),  # rule 1: NODATA only
            **{name: ([1101, 0], [0.7, 0.3]) for name in ids[2:]},
        }
    )
    sentences = _sentences(
        [
            ("s2", ["p2", "p3"], "original"),  # rule 2: p2's only sentence links two polygons
            ("s3", ["p3"], "nllb"),
            *[(f"s{index}", [f"p{index}"], "original") for index in range(4, 10)],
            ("x9", ["p9"], "unsupported"),
        ]
    )
    yes = _decisions({f"s{index}": "yes" for index in range(2, 10)})
    return Corpus(
        sentences=sentences, decisions={"a": yes, "b": _decisions({})}, labels=labels, shapes=shapes
    )


def test_the_selection_counts_what_each_rule_leaves(e0_legend: Legend) -> None:
    selection = select_places(_corpus(), e0_legend, size=4)
    assert list(selection.counts) == list(RULES)
    assert list(selection.counts.values()) == [10, 8, 7, 6, 4]
    assert selection.places.height == 4


def test_the_selection_has_the_documented_columns(e0_legend: Legend) -> None:
    places = select_places(_corpus(), e0_legend, size=100).places
    assert places.columns == list(COLUMNS)
    assert places.height == 6
    assert set(places["polygon_id"].to_list()) == {f"p{index}" for index in range(4, 10)}
    assert places["gold_l1"].to_list() == [["MA2", "URBAN"]] * 6
    assert places.schema["gold_l1"] == pl.List(pl.String)
    for seed in SPLIT_SEEDS:
        assert set(places[split_column(seed)].to_list()) <= {TRAIN, VALIDATION, TEST}


def test_the_selection_is_in_sample_order(e0_legend: Legend) -> None:
    corpus = _corpus()
    places = select_places(corpus, e0_legend, size=100).places
    assert places["polygon_id"].to_list() == sample_places(places, 100, SAMPLE_SEED)["polygon_id"].to_list()


# --- Reading the corpus and writing the places ---------------------------------------------------------


def _write_corpus(folder: Path, corpus: Corpus) -> Path:
    (folder / "data" / "wikipedia" / "eng_Latn").mkdir(parents=True)
    corpus.sentences.with_columns(pl.lit("unused").alias("text")).write_parquet(
        folder / "data" / "wikipedia" / "eng_Latn" / "train-00000-of-00001.parquet"
    )
    for name, frame in (("shapes", corpus.shapes), ("eunis", corpus.labels)):
        (folder / "polygons" / name).mkdir(parents=True)
        frame.write_parquet(folder / "polygons" / name / "train-00000-of-00001.parquet")
    for index, name in enumerate(ROUNDS):
        path = folder / settings.LABELLING_ROUNDS[name]
        path.parent.mkdir(parents=True)
        decisions = list(corpus.decisions.values())[index]
        decisions.with_columns(pl.lit(None, pl.String).alias("failure")).write_parquet(path)
    return folder


def test_the_patterns_download_exactly_the_files_read(tmp_path: Path) -> None:
    folder = _write_corpus(tmp_path, _corpus())
    (folder / "embeddings").mkdir()
    (folder / "embeddings" / "train.parquet").touch()
    (folder / "README.md").touch()
    files = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    patterns = corpus_patterns(ROUNDS)
    matched = [name for name in files if any(fnmatch.fnmatch(name, pattern) for pattern in patterns)]
    assert matched == [name for name in files if not name.startswith("embeddings") and name != "README.md"]
    assert tuple(settings.LABELLING_ROUNDS) == ROUNDS


def test_the_corpus_is_read_from_a_local_copy(tmp_path: Path) -> None:
    corpus = _corpus()
    read = read_corpus(_write_corpus(tmp_path, corpus), ROUNDS)
    assert read.sentences.columns == ["id", "polygon_ids", "translation"]
    assert read.sentences.sort("id").rows() == corpus.sentences.sort("id").rows()
    assert read.shapes.rows() == corpus.shapes.rows()
    assert read.labels.select("polygon_id").rows() == corpus.labels.select("polygon_id").rows()
    assert list(read.decisions) == list(ROUNDS)
    assert read.decisions[ROUNDS[0]].columns == ["id", "decision"]


def test_aef_places_writes_the_places_and_reports_each_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    e0_legend_table: pl.DataFrame,
) -> None:
    source = _write_corpus(tmp_path / "corpus", _corpus())
    asked: dict[str, object] = {}

    def snapshot(repo: str, patterns: list[str], *, revision: str | None = None) -> Path:
        asked.update(repo=repo, patterns=patterns, revision=revision)
        return source

    monkeypatch.setattr(hub, "snapshot", snapshot)
    monkeypatch.setattr(alphaearth_cli, "eunis_legend", lambda _folder: e0_legend_table)
    root = tmp_path / "root"

    alphaearth_cli._aef_places(root, revision="abc", size=5)

    assert asked == {"repo": settings.SOURCE_DATASET, "patterns": corpus_patterns(ROUNDS), "revision": "abc"}
    places = pl.read_parquet(root / PLACES_FILE)
    assert places.columns == list(COLUMNS)
    assert places.height == 5
    written = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))
    assert written["revision"] == "abc"
    assert written["rounds"] == list(ROUNDS)
    assert written["counts"] == dict(zip(RULES, [10, 8, 7, 6, 5], strict=True))
    assert set(written["splits"]) == {str(seed) for seed in SPLIT_SEEDS}
    lines = [re.sub(f"^{TIME} ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert lines[:5] == [
        "polygons: 10",
        "eunis_label: 8",
        "english_sentence: 7",
        "area: 6",
        "sample: 5",
    ]
    assert [line.split(":")[0] for line in lines[5:]] == [f"split {seed}" for seed in SPLIT_SEEDS]
