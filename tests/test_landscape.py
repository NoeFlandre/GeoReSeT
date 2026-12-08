"""Photo evals sliced by the photo's SigLIP2 landscape score."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    class_f1,
    landscape,
    photo_scores,
    read_landscape,
    score_bins,
    shrinking_class,
    third_change,
    third_micro_f1,
    write_landscape,
)
from georeset_corpus_assessment.legend import Legend

IDS = [f"flickr/{index}" for index in range(6)]
SCORES = pl.DataFrame({"id": IDS, "score": [0.9, 0.1, 0.5, 0.3, 0.7, 0.2]})


def model_rows() -> pl.DataFrame:
    """Six photos: the three with the highest scores are hits, the others misses."""
    hits = {"flickr/0", "flickr/2", "flickr/4"}
    return pl.DataFrame(
        {
            "id": IDS,
            "gold_identifiers": [["MA211"] if i in hits else ["URBAN"] for i in IDS],
            "predicted": [["MA211"]] * 6,
        }
    )


def knn_rows() -> pl.DataFrame:
    """Neighbour answers for two photos, one per third, at k = 1."""
    return pl.DataFrame(
        {
            "id": ["flickr/0", "flickr/1"],
            "k": [1, 1],
            "gold_identifiers": [["MA211"], ["URBAN"]],
            "predicted": [["MA211"], ["MA211"]],
        }
    )


def rows(frame: pl.DataFrame, **match: object) -> list[dict[str, Any]]:
    for column, value in match.items():
        frame = frame.filter(pl.col(column) == value)
    return frame.to_dicts()


def test_photo_scores_are_keyed_like_the_eval_ids() -> None:
    shard = pl.DataFrame(
        {"platform": ["flickr", "mapillary"], "photo_id": ["7", "8"]},
    ).with_columns(score_landscape=pl.Series([0.25, 0.75]))

    assert photo_scores(shard).to_dicts() == [
        {"id": "flickr/7", "score": 0.25},
        {"id": "mapillary/8", "score": 0.75},
    ]


def test_bins_split_the_sample_into_equal_parts_by_score() -> None:
    bins = score_bins(SCORES, pl.Series("id", IDS), {"tercile": 3})

    assert dict(zip(bins["id"], bins["bin"], strict=True)) == {
        "flickr/1": 1,
        "flickr/5": 1,
        "flickr/3": 2,
        "flickr/2": 2,
        "flickr/4": 3,
        "flickr/0": 3,
    }
    assert set(bins["binning"]) == {"tercile"}


def test_bins_are_cut_on_the_sample_alone() -> None:
    others = pl.DataFrame({"id": ["flickr/9"], "score": [0.0]})

    bins = score_bins(pl.concat([SCORES, others]), pl.Series("id", IDS), {"half": 2})

    assert sorted(bins.filter(pl.col("bin") == 1)["id"]) == [
        "flickr/1",
        "flickr/3",
        "flickr/5",
    ]


def test_a_photo_without_a_score_is_refused() -> None:
    with pytest.raises(ValueError, match="1 photo has no landscape score"):
        score_bins(SCORES.head(5), pl.Series("id", IDS), {"tercile": 3})


def test_each_third_is_scored_with_its_size_and_score_range(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    thirds = rows(tables.scores, binning="tercile", method="model", level=1)
    assert [(row["bin"], row["texts"]) for row in thirds] == [(1, 2), (2, 2), (3, 2)]
    assert [row["micro_f1"] for row in thirds] == pytest.approx([0.0, 0.5, 1.0])
    assert (thirds[0]["score_low"], thirds[0]["score_high"]) == (0.1, 0.2)
    assert (thirds[2]["score_low"], thirds[2]["score_high"]) == (0.7, 0.9)
    assert thirds[0]["micro_f1_low"] <= thirds[0]["micro_f1_high"]


def test_deciles_are_scored_too(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    deciles = rows(tables.scores, binning="decile", method="model", level=1)
    assert sum(row["texts"] for row in deciles) == 6
    assert [row["bin"] for row in deciles] == sorted(row["bin"] for row in deciles)


def test_neighbours_are_scored_in_the_bins_of_the_model_sample(
    legend: Legend,
) -> None:
    tables = landscape(model_rows(), knn_rows(), SCORES, legend)

    knn = rows(tables.scores, binning="tercile", method="knn", k=1, level=1)
    assert [(row["bin"], row["texts"], row["micro_f1"]) for row in knn] == [
        (1, 1, 0.0),
        (3, 1, 1.0),
    ]


def test_each_bin_reports_its_class_mix_unweighted(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    mix = rows(tables.gold, binning="tercile", sample="model", level=1)
    assert [(row["bin"], row["identifier"], row["share"]) for row in mix] == [
        (1, "URBAN", 1.0),
        (2, "MA2", 0.5),
        (2, "URBAN", 0.5),
        (3, "MA2", 1.0),
    ]


def test_tables_read_back_from_their_folder(tmp_path: Path, legend: Legend) -> None:
    tables = landscape(model_rows(), knn_rows(), SCORES, legend)

    written = write_landscape(tmp_path, tables)
    read = read_landscape(tmp_path)

    assert written == [
        tmp_path / LANDSCAPE_SCORES,
        tmp_path / LANDSCAPE_GOLD,
        tmp_path / LANDSCAPE_CLASSES,
    ]
    assert read is not None
    assert read.scores.equals(tables.scores)
    assert read.gold.equals(tables.gold)
    assert read.classes.equals(tables.classes)


def test_a_folder_without_tables_has_no_landscape(tmp_path: Path) -> None:
    assert read_landscape(tmp_path) is None


def test_each_bin_has_a_majority_class_baseline_at_level_one(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    baseline = rows(tables.scores, binning="tercile", method="majority")
    # The middle third ties URBAN and MA2: the first identifier, MA2, is answered.
    assert [(row["bin"], row["level"], row["k"]) for row in baseline] == [
        (1, 1, None),
        (2, 1, None),
        (3, 1, None),
    ]
    assert [row["micro_f1"] for row in baseline] == pytest.approx([1.0, 0.5, 1.0])


def test_each_class_is_scored_in_each_bin(legend: Legend) -> None:
    tables = landscape(model_rows(), knn_rows(), SCORES, legend)

    middle = rows(tables.classes, binning="tercile", bin=2, level=1)
    assert [(row["identifier"], row["photos"], row["precision"], row["recall"]) for row in middle] == [
        ("MA2", 1, 0.5, 1.0),
        ("URBAN", 1, 0.0, 0.0),
    ]
    assert [row["f1"] for row in middle] == pytest.approx([2 / 3, 0.0])
    assert middle[0]["name"] == legend.name_of("MA2")


def test_a_map_class_is_named_by_its_prompt_description(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    urban = rows(tables.classes, binning="tercile", bin=1, level=1)
    assert urban[0]["name"] == "Built-up areas: towns, villages, industry, roads"


def test_a_class_missing_from_an_end_third_has_no_change(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    # MA2 is never true in the bottom third, nor URBAN in the top one.
    assert third_change(tables, "MA2") is None
    assert third_change(tables, "URBAN") is None


def test_the_class_losing_most_photos_to_the_top_third_is_found(
    legend: Legend,
) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    assert shrinking_class(tables) == ("URBAN", 2, 0)


def test_a_class_and_a_whole_third_have_their_f1(legend: Legend) -> None:
    tables = landscape(model_rows(), None, SCORES, legend)

    # The middle third: one MA2 hit, one URBAN miss, MA2 answered for both.
    assert class_f1(tables, "MA2", 2) == pytest.approx(2 / 3)
    assert class_f1(tables, "URBAN", 2) == 0.0
    assert third_micro_f1(tables, 2) == pytest.approx(0.5)
