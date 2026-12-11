"""Filter ablation: each filter against the unfiltered sample and two size-matched controls."""

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.ablation import (
    ABLATION_SCHEMA,
    Arm,
    contrast,
    control_keeps,
    examples,
    holm,
    removed_by_source,
    rescore,
    strata,
)
from georeset_corpus_assessment.filters import FILTERS
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.metrics import label_counts, score


def test_controls_drop_as_many_texts_as_the_filter_in_each_stratum() -> None:
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    drop = np.array([True, True, False, False, True, False, False, False])

    keeps = control_keeps(groups, drop, draws=50, seed=3)

    assert keeps.shape == (50, 8)
    for group in (0, 1, 2):
        dropped = (~keeps[:, groups == group]).sum(axis=1)
        assert (dropped == drop[groups == group].sum()).all()


def test_controls_vary_between_draws_and_repeat_with_the_seed() -> None:
    groups = np.zeros(20, dtype=np.int64)
    drop = np.arange(20) < 5

    keeps = control_keeps(groups, drop, draws=30, seed=1)

    assert len({row.tobytes() for row in keeps}) > 1
    np.testing.assert_array_equal(keeps, control_keeps(groups, drop, draws=30, seed=1))


def test_strata_group_texts_by_source_and_level_one_gold(legend: Legend) -> None:
    sources = ["wikipedia", "wikipedia", "website", "wikipedia"]
    gold = [frozenset({"MA211"}), frozenset({"MA21"}), frozenset({"MA211"}), frozenset({"URBAN"})]

    codes = strata(sources, gold, legend)

    assert codes[0] == codes[1]
    assert len({codes[0], codes[2], codes[3]}) == 3


def test_holm_multiplies_the_ordered_p_values_and_keeps_them_monotone() -> None:
    adjusted = holm(np.array([0.01, 0.04, 0.03, 0.5]))

    np.testing.assert_allclose(adjusted, [0.04, 0.09, 0.09, 0.5])


def test_holm_caps_at_one() -> None:
    np.testing.assert_allclose(holm(np.array([0.6, 0.9])), [1.0, 1.0])


def _sets(pairs: list[tuple[str, str]]) -> tuple[list[frozenset[str]], list[frozenset[str]]]:
    return [frozenset({g}) for g, _ in pairs], [frozenset({p}) for _, p in pairs]


def test_contrast_scores_each_arm_on_its_kept_texts() -> None:
    gold, predicted = _sets([("A", "A"), ("A", "B"), ("B", "B"), ("B", "A")])
    counts = label_counts(gold, predicted)
    everything = np.ones((1, 4), dtype=bool)
    without_misses = np.array([[True, False, True, False]])
    one_miss = np.array([[True, False, True, True], [True, True, True, False]])

    result = contrast(
        filtered=Arm(counts, without_misses),
        unfiltered=Arm(counts, everything),
        random=[Arm(counts, one_miss)],
        matched=[Arm(counts, one_miss)],
        resamples=200,
        seed=0,
    )

    micro = result["micro_f1"]
    assert micro["sentences"] == 4
    assert micro["removed"] == 2
    assert micro["unfiltered"] == pytest.approx(0.5)
    assert micro["filtered"] == pytest.approx(1.0)
    expected = np.mean([score([gold[i] for i in (0, 2, 3)], [predicted[i] for i in (0, 2, 3)]).micro_f1] * 2)
    assert micro["matched"] == pytest.approx(expected)
    assert micro["effect"] == pytest.approx(1.0 - expected)
    assert micro["vs_random"] == pytest.approx(1.0 - expected)
    assert micro["change"] == pytest.approx(0.5)
    assert micro["change_low"] <= micro["change"] <= micro["change_high"]
    assert micro["effect_low"] <= micro["effect_high"]
    assert 0 < micro["p_value"] <= 1


def test_contrast_pairs_resamples_with_controls_that_have_their_own_answers() -> None:
    gold, right = _sets([("A", "A"), ("B", "B"), ("A", "A")])
    _, wrong = _sets([("A", "B"), ("B", "A"), ("A", "B")])
    everything = np.ones((1, 3), dtype=bool)

    result = contrast(
        filtered=Arm(label_counts(gold, right), everything),
        unfiltered=Arm(label_counts(gold, wrong), everything),
        random=[Arm(label_counts(gold, wrong), everything)] * 3,
        matched=[Arm(label_counts(gold, wrong), everything), Arm(label_counts(gold, right), everything)],
        resamples=100,
        seed=0,
    )

    macro = result["macro_f1"]
    assert macro["removed"] == 0
    assert macro["matched"] == pytest.approx(0.5)
    assert macro["vs_random"] == pytest.approx(1.0)
    assert macro["effect_low"] == pytest.approx(0.0)
    assert macro["effect_high"] == pytest.approx(1.0)
    assert macro["p_value"] == pytest.approx(1.0)


def test_a_clear_effect_gets_a_small_p_value() -> None:
    gold, right = _sets([("A", "A"), ("B", "B")] * 50)
    _, wrong = _sets([("A", "B"), ("B", "A")] * 50)
    everything = np.ones((1, 100), dtype=bool)
    control = Arm(label_counts(gold, wrong), everything)

    result = contrast(
        filtered=Arm(label_counts(gold, right), everything),
        unfiltered=control,
        random=[control],
        matched=[control],
        resamples=100,
        seed=0,
    )

    assert result["micro_f1"]["p_value"] == pytest.approx(0.01)


def answers(count: int) -> pl.DataFrame:
    """``count`` answers: right on even rows, wrong on odd rows."""
    return pl.DataFrame(
        {
            "id": [f"s{i}" for i in range(count)],
            "gold_identifiers": [["MA211"]] * count,
            "predicted": [["MA211"] if i % 2 == 0 else ["URBAN"] for i in range(count)],
        }
    )


def flags(ids: list[str], **set_to: list[bool]) -> pl.DataFrame:
    columns = {name: set_to.get(name, [False] * len(ids)) for name in FILTERS}
    return pl.DataFrame({"id": ids, "source": ["wikipedia"] * len(ids), **columns})


def test_rescore_gives_one_row_per_filter_level_and_metric(legend: Legend) -> None:
    rows = answers(20)
    odd = [i % 2 == 1 for i in range(20)]
    table = flags(rows["id"].to_list(), repeated=odd)

    result = rescore(rows, table, legend, draws=20, resamples=50)

    assert result.schema == pl.Schema(ABLATION_SCHEMA)
    assert result.height == len(FILTERS) * len(legend.levels) * 2
    repeated = result.filter(
        pl.col("filter") == "repeated", pl.col("level") == 1, pl.col("metric") == "micro_f1"
    )
    assert repeated["removed"].item() == 10
    assert repeated["filtered"].item() == pytest.approx(1.0)
    assert repeated["unfiltered"].item() < 1.0
    untouched = result.filter(pl.col("filter") == "short")
    assert (untouched["removed"] == 0).all()
    assert (untouched["change"] == 0).all()


def test_rescore_leaves_out_answers_without_flags(legend: Legend) -> None:
    rows = answers(6)
    table = flags(["s0", "s1", "s2", "s3"])

    result = rescore(rows, table, legend, draws=5, resamples=10)

    assert (result["sentences"] == 4).all()


def test_removed_by_source_counts_each_filters_flags_per_source() -> None:
    table = flags(["a", "b", "c"], short=[True, True, False]).with_columns(
        source=pl.Series(["website", "wikipedia", "website"])
    )

    removed = removed_by_source(table)

    short = removed.filter(pl.col("filter") == "short").sort("source").to_dicts()
    assert short == [
        {"filter": "short", "source": "website", "sentences": 2, "removed": 1},
        {"filter": "short", "source": "wikipedia", "sentences": 1, "removed": 1},
    ]
    assert removed.height == len(FILTERS) * 2


def test_examples_keep_a_few_flagged_sentences_per_filter_and_source() -> None:
    sample = pl.DataFrame({"id": ["a", "b", "c", "d"], "text": ["A.", "B.", "C.", "D."]})
    table = flags(["a", "b", "c", "d"], short=[True, True, True, False]).with_columns(
        source=pl.Series(["website", "website", "wikipedia", "website"])
    )

    chosen = examples(sample, table, per_source=1)

    assert chosen.columns == ["filter", "source", "id", "text"]
    assert chosen["filter"].unique().to_list() == ["short"]
    assert sorted(chosen["source"].to_list()) == ["website", "wikipedia"]
    assert chosen.filter(pl.col("source") == "wikipedia")["text"].to_list() == ["C."]
    assert chosen.equals(examples(sample, table, per_source=1))
