"""The nearest-neighbour runs again with each filter's sentences out of the neighbour pool."""

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.ablation import ABLATION_SCHEMA
from georeset_corpus_assessment.ablation_knn import METHODS, rerun, surviving
from georeset_corpus_assessment.filters import FILTERS
from georeset_corpus_assessment.knn import build_sets, parent_cell
from georeset_corpus_assessment.legend import Legend
from support import cell, nearest_by_dot

# (id, city, polygon, gold codes, vector): Rome is the test region. Paris holds two
# lake sentences and, under polygon way/9, misleading ones: lake-like vectors on urban land.
ROWS = [
    ("p1", "paris", "way/1", [1101], [0.0, 1.0]),
    ("p2", "paris", "way/2", [1101], [0.1, 0.9]),
    ("p3", "paris", "way/3", [0], [1.0, 0.0]),
    ("p4", "paris", "way/4", [0], [0.9, 0.1]),
    ("n1", "paris", "way/9", [0], [0.0, 1.0]),
    ("n2", "paris", "way/9", [0], [0.05, 1.0]),
    ("n3", "paris", "way/9", [0], [0.0, 0.95]),
    ("r1", "rome", "way/5", [1101], [0.02, 1.0]),
    ("r2", "rome", "way/6", [0], [1.0, 0.02]),
    ("r3", "rome", "way/5", [1101], [0.0, 1.0]),
]


def sets(legend: Legend):
    pool = pl.DataFrame(
        {
            "id": [row[0] for row in ROWS],
            "cell": [cell(row[1]) for row in ROWS],
            "polygon_id": [row[2] for row in ROWS],
            "text": [f"text {row[0]}" for row in ROWS],
            "gold_codes": [row[3] for row in ROWS],
        }
    )
    vectors = pl.DataFrame(
        {
            "id": [row[0] for row in ROWS],
            "vector": pl.Series([row[4] for row in ROWS], dtype=pl.Array(pl.Float32, 2)),
        }
    )
    order = pool.filter(pl.col("id").is_in(["r1", "r2"]))
    return build_sets(pool, order, vectors, legend=legend, area=frozenset({parent_cell(cell("rome"))}))


def flags(**set_to: list[str]) -> pl.DataFrame:
    ids = [row[0] for row in ROWS]
    columns = {name: [i in set_to.get(name, []) for i in ids] for name in FILTERS}
    return pl.DataFrame({"id": ids, "source": ["website"] * 7 + ["wikipedia"] * 3, **columns})


def test_rerun_gives_one_row_per_filter_method_level_and_metric(legend: Legend) -> None:
    result = rerun(sets(legend), flags(), legend, nearest=nearest_by_dot, k=1, draws=2, resamples=20)

    assert result.schema == pl.Schema({"method": pl.String, **ABLATION_SCHEMA})
    assert result.height == len(FILTERS) * len(METHODS) * len(legend.levels) * 2
    assert (result["removed"] == 0).all()


def test_dropping_misleading_neighbours_helps_the_sentences_it_misled(legend: Legend) -> None:
    misleading = flags(repeated=["n1", "n2", "n3"])

    result = rerun(sets(legend), misleading, legend, nearest=nearest_by_dot, k=3, draws=3, resamples=50)

    row = result.filter(
        pl.col("method") == "knn",
        pl.col("filter") == "repeated",
        pl.col("level") == 1,
        pl.col("metric") == "micro_f1",
    ).to_dicts()[0]
    assert row["sentences"] == 2
    assert row["removed"] == 3
    assert row["filtered"] == pytest.approx(1.0)
    assert row["filtered"] > row["unfiltered"]


def test_test_sentences_that_any_filter_flags_are_left_out_of_every_arm(legend: Legend) -> None:
    result = rerun(
        sets(legend), flags(short=["r2"]), legend, nearest=nearest_by_dot, k=1, draws=2, resamples=20
    )

    sentences = result.filter(pl.col("method") == "knn")
    assert (sentences["sentences"] == 1).all()


def test_a_place_is_tested_only_if_every_arm_keeps_one_of_its_sentences() -> None:
    polygons = np.array([0, 0, 1, 2, 2])
    keeps = np.array(
        [
            [True, False, True, True, True],
            [False, True, True, False, False],
        ]
    )

    assert surviving(polygons, keeps).tolist() == [True, True, False]


def test_places_are_rebuilt_from_the_kept_sentences_of_the_fixed_test_places(legend: Legend) -> None:
    # r3 shares polygon way/5 with r1, so way/5 keeps a sentence when the filter drops r1.
    result = rerun(
        sets(legend), flags(listing=["r1"]), legend, nearest=nearest_by_dot, k=1, draws=1, resamples=20
    )

    places = result.filter(pl.col("method") == "knn_places", pl.col("filter") == "listing")
    assert set(places["sentences"].to_list()) <= {1, 2}
    assert (places["sentences"] >= 1).all()


def test_rerun_refuses_a_sample_whose_test_sentences_are_all_flagged(legend: Legend) -> None:
    with pytest.raises(ValueError, match="no test sentence"):
        rerun(
            sets(legend), flags(short=["r1", "r2"]), legend, nearest=nearest_by_dot, k=1, draws=1, resamples=5
        )
