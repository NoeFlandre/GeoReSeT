"""LFM and Gemma pools scored again on the texts both of their samples hold."""

from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.shared import (
    SHARED_SCORES,
    read_shared,
    shared_ids,
    shared_scores,
    write_shared,
)


def answers(ids: list[str], hits: set[str]) -> pl.DataFrame:
    """Answers for ``ids``: the ones in ``hits`` are right, the others wrong."""
    return pl.DataFrame(
        {
            "id": ids,
            "gold_identifiers": [["MA211"]] * len(ids),
            "predicted": [["MA211"] if i in hits else ["URBAN"] for i in ids],
        }
    )


def test_shared_ids_are_those_of_both_samples_in_the_first_ones_order() -> None:
    lfm = pl.Series("id", ["c", "a", "b"])
    gemma = pl.Series("id", ["b", "d", "c"])

    assert shared_ids(lfm, gemma).to_list() == ["c", "b"]


def test_only_the_shared_texts_are_scored(legend: Legend) -> None:
    model = answers(["a", "b", "c"], hits={"a", "b"})

    scores = shared_scores(model, None, pl.Series("id", ["a", "b"]), legend)

    level_one = scores.filter(pl.col("level") == 1).to_dicts()
    assert [(row["method"], row["texts"]) for row in level_one] == [("model", 2)]
    assert level_one[0]["micro_f1"] == pytest.approx(1.0)
    assert "source" not in scores.columns


def test_neighbours_are_scored_on_their_shared_test_texts(legend: Legend) -> None:
    model = answers(["a", "b", "c"], hits={"a"})
    knn = answers(["a", "c"], hits={"c"}).with_columns(k=pl.lit(1))

    scores = shared_scores(model, knn, pl.Series("id", ["a", "c"]), legend)

    knn_one = scores.filter(pl.col("method") == "knn", pl.col("level") == 1)
    assert knn_one.select("k", "texts").to_dicts() == [{"k": 1, "texts": 2}]
    assert knn_one["micro_f1"][0] == pytest.approx(0.5)


def test_scores_read_back_from_their_folder(tmp_path: Path, legend: Legend) -> None:
    scores = shared_scores(answers(["a", "b"], hits={"a"}), None, pl.Series("id", ["a"]), legend)

    assert write_shared(tmp_path, scores) == tmp_path / SHARED_SCORES
    read = read_shared(tmp_path)
    assert read is not None
    assert read.equals(scores)
    assert read_shared(tmp_path / "other") is None


def test_neighbours_with_no_shared_test_text_are_left_out(legend: Legend) -> None:
    model = answers(["a", "b"], hits={"a"})
    knn = answers(["b"], hits={"b"}).with_columns(k=pl.lit(1))

    scores = shared_scores(model, knn, pl.Series("id", ["a"]), legend)

    assert set(scores["method"]) == {"model"}
