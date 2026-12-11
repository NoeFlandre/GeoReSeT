"""The photo evals scored on the photos dataset's flags: 360° against flat, and each location flag."""

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.metrics import label_counts
from georeset_corpus_assessment.photo_flags import (
    ALONE_SCHEMA,
    KNN_K,
    LOCATION_FLAGS,
    SHAPE_SCHEMA,
    alone,
    flagged_alone,
    gap,
    matched_picks,
    photo_flags,
    report,
    score_pool,
    shape_gaps,
    shape_weights,
)

RIGHT, WRONG = ["MA211"], ["URBAN"]


def published_flags(count: int, platform: str = "mapillary", **set_to: list[bool | None]) -> pl.DataFrame:
    """``count`` rows of the photos dataset's ``flags`` table, every flag False unless set."""
    names = (*LOCATION_FLAGS, "is_360")
    return pl.DataFrame(
        {
            "platform": [platform] * count,
            "photo_id": [str(i) for i in range(count)],
            **{name: set_to.get(name, [False] * count) for name in names},
        },
        schema_overrides=dict.fromkeys(names, pl.Boolean),
    )


def test_photo_flags_key_photos_as_the_assessment_does_and_read_a_missing_flag_as_false() -> None:
    table = photo_flags(published_flags(2, platform="flickr", at_sea=[True, None]))

    assert table["id"].to_list() == ["flickr/0", "flickr/1"]
    assert table["source"].to_list() == ["flickr", "flickr"]
    assert table["at_sea"].to_list() == [True, False]
    assert table.columns == ["id", "source", *LOCATION_FLAGS, "is_360"]


def test_class_mix_gives_the_flat_photos_the_360_photos_mix_of_classes() -> None:
    is_360 = pl.Series([True, True, False, False, False, False])
    classes = pl.Series(["a", "b", "a", "a", "a", "b"])

    weights = shape_weights(is_360, classes, pl.Series(["c"] * 6))["class_mix"]

    flat = ~is_360.to_numpy()
    on_a = weights[flat & (classes == "a").to_numpy()].sum() / weights[flat].sum()
    assert on_a == pytest.approx(0.5)
    assert (weights[~flat] == 1).all()


def test_same_cells_keep_cells_with_both_kinds_and_weigh_their_flat_photos_as_their_360s() -> None:
    is_360 = pl.Series([True, False, False, True, False])
    cells = pl.Series(["x", "x", "x", "y", "z"])

    weights = shape_weights(is_360, pl.Series(["a"] * 5), cells)

    np.testing.assert_allclose(weights["same_cells"], [1, 0.5, 0.5, 0, 0])
    np.testing.assert_allclose(weights["raw"], 1)


def test_gap_is_the_360_photos_f1_minus_the_flat_photos_with_an_interval_around_it() -> None:
    counts = label_counts(
        [frozenset(RIGHT)] * 8, [frozenset(RIGHT)] * 4 + [frozenset(RIGHT), frozenset(WRONG)] * 2
    )
    is_360 = np.arange(8) < 4

    result = gap(counts, is_360, np.ones(8), resamples=200, seed=1)

    micro = result["micro_f1"]
    assert micro["f1_360"] == pytest.approx(1.0)
    assert micro["f1_flat"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 2))
    assert micro["gap"] == pytest.approx(micro["f1_360"] - micro["f1_flat"])
    assert micro["gap_low"] <= micro["gap"] <= micro["gap_high"]
    assert result == gap(counts, is_360, np.ones(8), resamples=200, seed=1)


def test_gap_leaves_out_photos_of_weight_zero() -> None:
    counts = label_counts(
        [frozenset(RIGHT)] * 4,
        [frozenset(RIGHT), frozenset(RIGHT), frozenset(WRONG)] * 1 + [frozenset(RIGHT)],
    )
    weights = np.array([1.0, 1.0, 0.0, 1.0])

    result = gap(counts, np.array([True, False, False, False]), weights, resamples=20)

    assert result["micro_f1"]["gap"] == pytest.approx(0.0)


def shape_rows(cells: list[str]) -> pl.DataFrame:
    """Two 360° photos answered right, then flat photos answered wrong, in ``cells``."""
    count = len(cells)
    return pl.DataFrame(
        {
            "gold_identifiers": [RIGHT] * count,
            "predicted": [RIGHT, RIGHT] + [WRONG] * (count - 2),
            "cell": cells,
            "is_360": [True, True] + [False] * (count - 2),
        }
    )


def test_shape_gaps_give_every_comparison_level_and_metric(legend: Legend) -> None:
    table = shape_gaps(shape_rows(["x", "y", "x", "z"]), legend, resamples=20)

    assert table.schema == pl.Schema(SHAPE_SCHEMA)
    assert table.height == 3 * len(legend.levels) * 2
    same = table.filter(comparison="same_cells", level=1, metric="micro_f1").row(0, named=True)
    assert (same["photos_360"], same["photos_flat"], same["cells"]) == (1, 1, 1)
    assert same["gap"] == pytest.approx(1.0)
    assert table.filter(comparison="raw")["cells"].is_null().all()


def test_shape_gaps_leave_out_a_comparison_without_both_kinds(legend: Legend) -> None:
    table = shape_gaps(shape_rows(["x", "x", "y", "y"]), legend, resamples=20)

    assert set(table["comparison"]) == {"raw", "class_mix"}


def test_matched_picks_take_unchosen_rows_as_many_per_group_as_chosen_or_all_there_are() -> None:
    groups = np.array([0, 0, 0, 0, 1, 1, 1])
    chosen = np.array([True, False, False, False, True, True, False])

    picks = matched_picks(groups, chosen, draws=30, seed=2)

    assert not (picks & chosen).any()
    assert (picks[:, groups == 0].sum(axis=1) == 1).all()
    assert (picks[:, groups == 1].sum(axis=1) == 1).all()
    assert len({row.tobytes() for row in picks}) > 1


def test_alone_compares_the_chosen_texts_with_matched_unchosen_ones() -> None:
    counts = label_counts([frozenset(RIGHT)] * 6, [frozenset(RIGHT)] * 2 + [frozenset(WRONG)] * 4)
    chosen = np.arange(6) < 2

    result = alone(counts, chosen, np.zeros(6, dtype=np.int64), draws=10, resamples=30)

    micro = result["micro_f1"]
    assert micro["flagged"] == 2
    assert (micro["f1_flagged"], micro["f1_unflagged"], micro["gap"]) == pytest.approx((1.0, 0.0, 1.0))
    assert micro["gap_low"] == pytest.approx(1.0)


def answers(count: int) -> pl.DataFrame:
    """``count`` photo answers: right on the first half, wrong on the rest."""
    return pl.DataFrame(
        {
            "id": [f"mapillary/{i}" for i in range(count)],
            "cell": ["x", "y"] * (count // 2),
            "gold_identifiers": [RIGHT] * count,
            "predicted": [RIGHT] * (count // 2) + [WRONG] * (count - count // 2),
        }
    )


def test_flagged_alone_gives_each_flag_that_marks_answers(legend: Legend) -> None:
    flags = photo_flags(published_flags(8, at_sea=[True] * 2 + [False] * 6))

    table = flagged_alone(answers(8), flags, legend, draws=5, resamples=20)

    assert table.schema == pl.Schema(ALONE_SCHEMA)
    assert set(table["flag"]) == {"at_sea"}
    assert table.height == len(legend.levels) * 2


def test_score_pool_scores_the_llm_and_knn_at_its_k_on_both_questions(legend: Legend) -> None:
    llm = answers(8)
    knn = pl.concat([llm.drop("cell").with_columns(k=pl.lit(k)) for k in (1, KNN_K)]).with_columns(
        predicted=pl.when(pl.col("k") == 1).then(pl.lit(WRONG)).otherwise("predicted")
    )
    flags = photo_flags(published_flags(8, is_360=[True, False] * 4, bad_location=[True] + [False] * 7))

    tables = score_pool(llm, knn, flags, legend, draws=5, resamples=20)

    assert set(tables) == {"shape", "rescored", "alone"}
    for table in tables.values():
        assert set(table["method"]) == {"llm", "knn"}
    assert set(tables["rescored"]["flag"]) == set(LOCATION_FLAGS)
    raw = tables["shape"].filter(method="knn", comparison="raw", level=1, metric="micro_f1")
    assert raw["f1_360"].item() + raw["f1_flat"].item() > 0


def test_report_keys_each_pool_and_counts_each_mapillary_photo_once(legend: Legend) -> None:
    flags = photo_flags(published_flags(8, is_360=[True] + [False] * 7))
    tables = score_pool(
        answers(8), answers(8).with_columns(k=pl.lit(KNN_K)), flags, legend, draws=3, resamples=5
    )

    result = report({("eunis", "gemma4"): tables, ("eunis", "lfm3_vl"): tables}, answers(4)["id"], flags)

    assert (result["knn_k"], result["mapillary_photos"], result["mapillary_360"]) == (KNN_K, 4, 1)
    shape = result["shape"]
    assert isinstance(shape, list)
    assert {(row["task"], row["captioner"]) for row in shape} == {("eunis", "gemma4"), ("eunis", "lfm3_vl")}
