import numpy as np
import pytest

from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.metrics import (
    bootstrap_f1,
    bootstrap_levels,
    f1,
    label_counts,
    score,
    score_levels,
    weighted_f1,
    weighted_intervals,
)


def test_f1_is_zero_when_nothing_is_present() -> None:
    assert f1(0, 0, 0) == 0.0


def test_f1_matches_the_standard_formula() -> None:
    assert f1(2, 1, 1) == pytest.approx(4 / 6)


def test_score_is_perfect_when_predictions_match() -> None:
    gold = [frozenset({"a"}), frozenset({"a", "b"})]
    result = score(gold, gold)
    assert result.micro_f1 == pytest.approx(1.0)
    assert result.macro_f1 == pytest.approx(1.0)
    assert result.labels == 2


def test_micro_and_macro_differ_with_unbalanced_labels() -> None:
    gold = [frozenset({"common"}), frozenset({"common"}), frozenset({"rare"})]
    predicted = [frozenset({"common"}), frozenset({"common"}), frozenset()]
    result = score(gold, predicted)
    assert result.micro_f1 == pytest.approx(4 / 5)
    assert result.macro_f1 == pytest.approx((1.0 + 0.0) / 2)


def test_score_of_empty_input_is_zero() -> None:
    result = score([], [])
    assert result.micro_f1 == 0.0
    assert result.macro_f1 == 0.0
    assert result.labels == 0


def test_score_levels_rolls_up_before_scoring(legend: Legend) -> None:
    gold = [frozenset({"MA211"})]
    predicted = [frozenset({"MA22"})]
    scores = score_levels(legend, gold, predicted)
    assert scores[1].micro_f1 == pytest.approx(1.0)
    assert scores[3].micro_f1 == pytest.approx(0.0)


def test_bootstrap_interval_of_a_perfect_slice_is_a_point() -> None:
    gold = [frozenset({"a"}), frozenset({"b"}), frozenset({"a", "b"})]

    micro, macro = bootstrap_f1(gold, gold)

    assert (micro.low, micro.high) == (1.0, 1.0)
    assert (macro.low, macro.high) == (1.0, 1.0)


def test_bootstrap_interval_brackets_the_score() -> None:
    gold = [frozenset({"common"})] * 30 + [frozenset({"rare"})] * 10
    predicted = [frozenset({"common"})] * 25 + [frozenset({"rare"})] * 15
    point = score(gold, predicted)

    micro, macro = bootstrap_f1(gold, predicted)

    assert micro.low < point.micro_f1 < micro.high
    assert macro.low < point.macro_f1 < macro.high
    assert micro.low >= 0.0
    assert micro.high <= 1.0


def test_bootstrap_interval_narrows_with_more_texts() -> None:
    def width(copies: int) -> float:
        gold = [frozenset({"a"}), frozenset({"b"})] * copies
        predicted = [frozenset({"a"}), frozenset({"a"})] * copies
        micro, _ = bootstrap_f1(gold, predicted)
        return micro.high - micro.low

    assert width(200) < width(10) / 2


def test_bootstrap_is_reproducible() -> None:
    gold = [frozenset({"a"}), frozenset({"b"}), frozenset({"c"})] * 5
    predicted = [frozenset({"a"}), frozenset({"c"}), frozenset()] * 5

    assert bootstrap_f1(gold, predicted) == bootstrap_f1(gold, predicted)


def test_bootstrap_of_no_texts_is_zero() -> None:
    micro, macro = bootstrap_f1([], [])

    assert (micro.low, micro.high, macro.low, macro.high) == (0.0, 0.0, 0.0, 0.0)


def test_bootstrap_levels_rolls_the_labels_up(legend: Legend) -> None:
    gold = [frozenset({"MA211"}), frozenset({"URBAN"})] * 5
    predicted = [frozenset({"MA22"}), frozenset({"URBAN"})] * 5

    intervals = bootstrap_levels(legend, gold, predicted)

    assert sorted(intervals) == [1, 2, 3]
    assert intervals[1] == bootstrap_f1(
        [legend.roll_up(labels, 1) for labels in gold],
        [legend.roll_up(labels, 1) for labels in predicted],
    )
    # At level 1 both answers are right; at level 3 MA22 misses MA211.
    assert intervals[1][0].low == 1.0
    assert intervals[3][0].high < 1.0


def test_label_counts_mark_each_true_positive_false_positive_and_false_negative_once() -> None:
    counts = label_counts([frozenset({"a", "b"})], [frozenset({"a", "c"})])

    # Labels a, b, c: a found, c guessed wrongly, b missed.
    np.testing.assert_array_equal(counts, [[[1, 0, 0], [0, 0, 1], [0, 1, 0]]])


def test_a_text_weighing_less_than_one_still_scores() -> None:
    counts = label_counts([frozenset({"a"})], [frozenset({"a"})])

    np.testing.assert_array_equal(weighted_f1(counts, np.array([[0.25]], dtype=np.float32)), [[1.0, 1.0]])


def test_the_micro_and_macro_intervals_are_kept_apart() -> None:
    # One text, drawn in every resample: micro F1 2/3, macro F1 (1 + 0) / 2.
    counts = label_counts([frozenset({"a", "b"})], [frozenset({"a"})])

    micro, macro = weighted_intervals(counts, np.ones(1, dtype=np.float32), resamples=10)

    assert (micro.low, micro.high) == pytest.approx((2 / 3, 2 / 3))
    assert (macro.low, macro.high) == pytest.approx((0.5, 0.5))
