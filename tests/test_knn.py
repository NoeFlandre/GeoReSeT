import hashlib
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.identifiers import Cell
from georeset_corpus_assessment.knn import (
    build_sets,
    choose_test_area,
    fill_by_text,
    parent_cell,
    predict,
    run_knn,
    score_knn,
    score_languages,
    split,
    text_keys,
    vectors_by_key,
    vote,
)
from georeset_corpus_assessment.legend import Legend
from support import cell, nearest_by_dot


def pool_rows() -> pl.DataFrame:
    rows = [
        ("p1", "paris", "a cafe", ["URBAN"]),
        ("p2", "paris", "a park", ["V11"]),
        ("r1", "rome", "a cafe", ["URBAN"]),
        ("r2", "rome", "a forest", ["T17"]),
        ("o1", "oslo", "a fjord", ["SEA"]),
    ]
    return pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "cell": [cell(r[1]) for r in rows],
            "text": [r[2] for r in rows],
            "gold_identifiers": [r[3] for r in rows],
        }
    )


def test_parent_cell_is_the_resolution_2_ancestor() -> None:
    parent = parent_cell(cell("paris"))
    assert h3.get_resolution(parent) == 2
    assert h3.cell_to_parent(cell("paris"), 2) == parent


def test_the_test_area_takes_a_seeded_share_of_the_cells() -> None:
    parents = [Cell(f"cell{i}") for i in range(10)]
    chosen = choose_test_area(parents * 3, seed=42, share=0.2)
    assert len(chosen) == 2
    assert chosen <= set(parents)
    assert chosen == choose_test_area(list(reversed(parents)), seed=42, share=0.2)
    assert chosen != choose_test_area(parents, seed=7, share=0.2)


def test_split_keeps_test_cells_apart_and_drops_copied_texts() -> None:
    pool = pool_rows()
    order = pool.filter(pl.col("id").is_in(["p1", "r2", "o1"]))
    rome = parent_cell(cell("rome"))
    parts = split(pool, order, frozenset({rome}))
    assert parts.test["id"].to_list() == ["r2"]
    assert set(parts.train["id"].to_list()) == {"p1", "p2", "o1"}
    assert set(parts.train["parent"].to_list()).isdisjoint(parts.test["parent"].to_list())
    assert parts.dropped_copies == 0


def test_split_drops_training_rows_whose_text_is_in_test() -> None:
    pool = pool_rows()
    rome = parent_cell(cell("rome"))
    parts = split(pool, pool, frozenset({rome}))
    assert set(parts.test["id"].to_list()) == {"r1", "r2"}
    assert "p1" not in parts.train["id"].to_list()
    assert parts.dropped_copies == 1


def test_split_drops_no_copies_from_a_pool_without_texts() -> None:
    pool = pool_rows()
    rome = parent_cell(cell("rome"))
    parts = split(pool.drop("text"), pool, frozenset({rome}))
    assert set(parts.train["id"].to_list()) == {"p1", "p2", "o1"}
    assert parts.dropped_copies == 0


def test_fill_by_text_gives_repeated_texts_the_stored_vector() -> None:
    texts = pl.DataFrame({"id": ["a", "b", "c"], "text": ["x", "x", "y"]})
    vectors = pl.DataFrame({"id": ["a"], "vector": [[1.0, 0.0]]})
    filled = fill_by_text(texts, vectors)
    assert filled.sort("id")["id"].to_list() == ["a", "b"]
    assert filled.filter(pl.col("id") == "b")["vector"].to_list() == [[1.0, 0.0]]


def test_vote_keeps_classes_held_by_half_the_neighbours() -> None:
    assert vote([["URBAN"], ["URBAN", "V11"], ["V11"], ["T17"]], 0.5) == [
        "URBAN",
        "V11",
    ]


def test_vote_falls_back_to_the_most_held_class() -> None:
    assert vote([["T17"], ["URBAN"], ["URBAN"]], 0.9) == ["URBAN"]
    assert vote([["V11"], ["T17"]], 0.9) == ["T17"]


def test_predict_answers_every_test_row_for_every_k() -> None:
    train = pl.DataFrame({"id": ["t1", "t2", "t3"], "gold_identifiers": [["URBAN"], ["URBAN"], ["SEA"]]})
    test = pl.DataFrame({"id": ["q1"], "gold_identifiers": [["URBAN"]]})
    neighbours = np.array([[2, 0, 1]])
    rows = predict(test, train, neighbours, ks=(1, 3), share=0.5)
    assert rows.sort("k")["predicted"].to_list() == [["SEA"], ["URBAN"]]
    assert rows["gold_identifiers"].to_list() == [["URBAN"], ["URBAN"]]


def test_predict_rejects_a_k_larger_than_the_neighbours_found() -> None:
    train = pl.DataFrame({"id": ["t1"], "gold_identifiers": [["URBAN"]]})
    test = pl.DataFrame({"id": ["q1"], "gold_identifiers": [["URBAN"]]})
    with pytest.raises(ValueError, match="neighbours"):
        predict(test, train, np.array([[0]]), ks=(2,), share=0.5)


def test_score_knn_gives_one_row_per_k_and_level_with_the_baseline(
    legend: Legend,
) -> None:
    predictions = pl.DataFrame(
        {
            "id": ["q1", "q2", "q1", "q2"],
            "k": [1, 1, 5, 5],
            "gold_identifiers": [["MA211"], ["URBAN"], ["MA211"], ["URBAN"]],
            "predicted": [["MA211"], ["MA211"], ["URBAN"], ["URBAN"]],
        }
    )
    scores = score_knn(predictions, legend).sort("k", "level")
    assert scores["k"].to_list() == [1, 1, 1, 5, 5, 5]
    assert scores["sentences"].to_list() == [2] * 6
    level3 = scores.filter(pl.col("level") == 3)
    assert level3["micro_f1"].to_list() == [0.5, 0.5]
    assert level3["baseline_micro_f1"].to_list() == [0.5, 0.5]


def test_run_knn_splits_searches_votes_and_reports(legend: Legend) -> None:
    pool = (
        pool_rows()
        .drop("gold_identifiers")
        .with_columns(pl.Series("gold_codes", [[0], [1101], [0], [1200], [1101]]))
    )
    order = pool.filter(pl.col("id").is_in(["r1", "r2", "p2"]))
    vectors = pl.DataFrame(
        {
            "id": ["p1", "p2", "r1", "r2", "o1"],
            "vector": pl.Series(
                [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]],
                dtype=pl.Array(pl.Float32, 2),
            ),
        }
    )
    rome = parent_cell(cell("rome"))
    sets = build_sets(pool, order, vectors, legend=legend, area=frozenset({rome}))
    report = run_knn(sets, legend=legend, nearest=nearest_by_dot, ks=(1, 2))
    assert sets.summary == {
        "test_sentences": 2,
        "train_sentences": 2,
        "train_dropped_copies": 1,
        "train_without_vector": 0,
        "test_cells": 1,
        "train_cells": 2,
    }
    r1 = report.predictions.filter(pl.col("id") == "r1").sort("k")
    assert r1["predicted"].to_list() == [["MA211"], ["MA211"]]
    r1_neighbours = report.neighbours.filter(pl.col("id") == "r1")
    assert r1_neighbours["neighbours"].to_list() == [["o1", "p2"]]
    assert r1_neighbours["similarities"].to_list()[0] == pytest.approx([0.6, 0.0])
    assert set(report.metrics["k"].to_list()) == {1, 2}
    assert sets.regions.sort("test")["test"].to_list() == [False, False, True]
    assert sets.regions.filter(pl.col("test"))["parent"].to_list() == [rome]


def test_a_test_text_without_a_vector_is_refused(legend: Legend) -> None:
    pool = (
        pool_rows()
        .drop("gold_identifiers")
        .with_columns(pl.Series("gold_codes", [[0], [1101], [0], [1200], [1101]]))
    )
    order = pool.filter(pl.col("id").is_in(["r1", "r2", "p2"]))
    vectors = pl.DataFrame(
        {
            "id": ["p1", "p2", "r1", "o1"],
            "vector": pl.Series(
                [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.6, 0.8]],
                dtype=pl.Array(pl.Float32, 2),
            ),
        }
    )
    rome = parent_cell(cell("rome"))

    with pytest.raises(ValueError, match="1 test text has no vector"):
        build_sets(pool, order, vectors, legend=legend, area=frozenset({rome}))


def test_vectors_by_key_gives_each_sentence_its_text_vector() -> None:
    texts = pl.DataFrame({"id": ["a", "b", "c"], "text": ["x", "x", "y"]})
    key = hashlib.sha256(b"x").hexdigest()
    stored = pl.DataFrame({"key": [key, key], "vector": [[1.0], [1.0]]})
    found = vectors_by_key(text_keys(texts), stored)
    assert found.sort("id")["id"].to_list() == ["a", "b"]


def test_score_languages_scores_each_k_per_source_language(legend: Legend) -> None:
    predictions = pl.DataFrame(
        {
            "id": ["a", "b", "a", "b"],
            "k": [1, 1, 5, 5],
            "gold_identifiers": [["URBAN"], ["MA211"]] * 2,
            "predicted": [["URBAN"], ["URBAN"], ["URBAN"], ["MA211"]],
        }
    )
    test = pl.DataFrame({"id": ["a", "b"], "language": ["fra_Latn", "deu_Latn"]})
    scores = score_languages(predictions, test, legend, ["fra_Latn", "deu_Latn"])
    level_one = scores.filter(pl.col("level") == 1)
    assert level_one.select("k", "language", "micro_f1").rows() == [
        (1, "fra_Latn", 1.0),
        (1, "deu_Latn", 0.0),
        (5, "fra_Latn", 1.0),
        (5, "deu_Latn", 1.0),
    ]


def test_vector_files_prefer_the_merged_file_then_the_shards(tmp_path: Path) -> None:
    from georeset_corpus_assessment.knn import vector_files  # noqa: PLC0415

    assert vector_files(tmp_path) == []
    (tmp_path / "vectors-shard-1-of-2.parquet").write_text("")
    (tmp_path / "vectors-shard-0-of-2.parquet").write_text("")
    assert vector_files(tmp_path) == [
        tmp_path / "vectors-shard-0-of-2.parquet",
        tmp_path / "vectors-shard-1-of-2.parquet",
    ]
    (tmp_path / "vectors.parquet").write_text("")
    assert vector_files(tmp_path) == [tmp_path / "vectors.parquet"]


def test_read_vectors_joins_the_shards_into_one_table(tmp_path: Path) -> None:
    from georeset_corpus_assessment.knn import read_vectors  # noqa: PLC0415

    pl.DataFrame({"id": ["a", "b"], "vector": [[1.0], [2.0]]}).write_parquet(
        tmp_path / "vectors-shard-0-of-2.parquet"
    )
    pl.DataFrame({"id": ["c"], "vector": [[3.0]]}).write_parquet(tmp_path / "vectors-shard-1-of-2.parquet")
    assert sorted(read_vectors(tmp_path)["id"].to_list()) == ["a", "b", "c"]


def test_matrix_reads_variable_list_vectors_as_a_float_array() -> None:
    from georeset_corpus_assessment.knn import _matrix  # noqa: PLC0415

    frame = pl.DataFrame({"vector": [[1.0, 2.0], [3.0, 4.0]]})
    matrix = _matrix(frame)
    assert matrix.shape == (2, 2)
    assert matrix.dtype == np.float32
