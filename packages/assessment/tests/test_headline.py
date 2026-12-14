"""The root card's findings, each computed from the scores."""

from dataclasses import replace

import polars as pl

from georeset_corpus_assessment.comparison import Variant, headline
from georeset_corpus_assessment.comparison.headline import knn_level_one, location_row, text_takeaways
from georeset_corpus_assessment.legend import Legend
from test_comparison import make_variant
from test_root_card_story import gap_table


def paired(legend: Legend, micro_f1: float, **fields: str) -> Variant:
    """Return a pool whose scores against its paired group have this micro F1."""
    pool = make_variant(legend, fields.pop("landuse", "yes"), 10)
    return replace(pool, balanced=pl.DataFrame({"micro_f1": [micro_f1]}), **fields)


def test_text_takeaways_give_one_bullet_per_finding(legend: Legend) -> None:
    pools = [
        paired(legend, 0.7),
        paired(legend, 0.2, landuse="no"),
        paired(legend, 0.3, sentences="translated"),
        paired(legend, 0.5, sentences="matched"),
    ]

    assert text_takeaways(pools) == (
        "- **Sentences labelled as describing land use say more about the land**: micro F1 +0.500 to "
        "+0.500 against the other sentences, per eval and labeller.\n"
        "- **Non-English sentences, machine-translated**, against English sentences of the same cells: "
        "micro F1 -0.200 to -0.200."
    )


def test_without_pairs_there_are_no_text_takeaways() -> None:
    assert not text_takeaways([])


def test_a_majority_tie_is_not_above_the_majority() -> None:
    rows = [{"macro_f1": 0.5, "baseline_macro_f1": 0.5}, {"macro_f1": 0.6, "baseline_macro_f1": 0.5}]

    assert headline._above_majority(rows) == 1


def test_the_signal_takeaway_names_neighbours_only_when_a_pool_has_them(legend: Legend) -> None:
    alone = replace(make_variant(legend, "yes", 10), knn=None)

    assert headline._signal_takeaway([alone]).endswith("the majority class in 0 of 1 evals.")
    assert "nearest neighbours in" in headline._signal_takeaway([make_variant(legend, "yes", 10)])


def test_a_pool_without_the_metric_has_no_location_row(legend: Legend) -> None:
    gaps = gap_table((0.1, 0.06), (0.01, 0.02)).filter(pl.col("metric") == "micro_f1")
    pool = replace(make_variant(legend, "yes", 10), location=gaps)

    assert location_row(pool, "macro_f1") is None


def test_a_zero_location_gap_is_no_win_for_the_words(legend: Legend) -> None:
    pool = replace(make_variant(legend, "yes", 10), location=gap_table((0.06, 0.06), (0.01, 0.02)))

    assert "alone on micro F1 in 0 of 1 pools" in headline._words_takeaway([pool])
    assert not headline._words_takeaway([make_variant(legend, "yes", 10)])


def test_neighbours_that_tie_the_model_do_not_score_above_it(legend: Legend) -> None:
    pool = make_variant(legend, "yes", 10)
    knn = knn_level_one(pool)
    assert knn is not None
    tied = replace(pool, held_out=pl.DataFrame({"level": [1], "micro_f1": [knn["micro_f1"]]}))

    assert "on micro F1 in 0 of 1 evals." in headline._predictors_takeaway([tied])
    assert not headline._predictors_takeaway([replace(pool, knn=None)])
