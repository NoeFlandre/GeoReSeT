"""Slicing a finished eval: scores per source, and the gold classes it is scored on."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from georeset_corpus_assessment.breakdown import (
    BY_SOURCE,
    GOLD_LABELS,
    breakdown,
    photo_sources,
    read_answers,
    read_breakdown,
    write_breakdown,
)
from georeset_corpus_assessment.legend import Legend, load_legend
from georeset_corpus_assessment.worldcover import legend_table as worldcover_table

SOURCES = pl.DataFrame({"id": ["a", "b", "c"], "source": ["wikipedia", "wikipedia", "website"]})


def model_rows() -> pl.DataFrame:
    """Three answers: a hit, a half hit with two gold classes, and a miss."""
    return pl.DataFrame(
        {
            "id": ["a", "b", "c"],
            "gold_identifiers": [["MA211"], ["MA211", "URBAN"], ["URBAN"]],
            "predicted": [["MA211"], ["URBAN"], ["MA22"]],
        }
    )


def knn_rows() -> pl.DataFrame:
    """Neighbour answers for two of the texts, at k = 1 and k = 5."""
    return pl.DataFrame(
        {
            "id": ["a", "a", "c", "c"],
            "k": [1, 5, 1, 5],
            "gold_identifiers": [["MA211"], ["MA211"], ["URBAN"], ["URBAN"]],
            "predicted": [["MA211"], ["URBAN"], ["URBAN"], ["URBAN"]],
        }
    )


def level_one(frame: pl.DataFrame, **match: object) -> list[dict[str, Any]]:
    rows = frame.filter(pl.col("level") == 1)
    for column, value in match.items():
        rows = rows.filter(pl.col(column) == value)
    return rows.to_dicts()


def test_model_scores_are_sliced_by_source(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    wikipedia, website = (
        level_one(tables.by_source, method="model", source=name)[0] for name in ("wikipedia", "website")
    )
    assert (wikipedia["texts"], website["texts"]) == (2, 1)
    assert wikipedia["k"] is None
    assert wikipedia["micro_f1"] == pytest.approx(0.8)
    assert wikipedia["macro_f1"] == pytest.approx((2 / 3 + 1) / 2)
    assert (website["micro_f1"], website["macro_f1"]) == (0.0, 0.0)


def test_each_score_has_a_bootstrap_interval(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    for row in level_one(tables.by_source):
        assert row["micro_f1_low"] <= row["micro_f1"] <= row["micro_f1_high"]
        assert row["macro_f1_low"] <= row["macro_f1"] <= row["macro_f1_high"]
    website = level_one(tables.by_source, source="website")[0]
    assert (website["micro_f1_low"], website["micro_f1_high"]) == (0.0, 0.0)


def test_sources_are_listed_by_size_then_name(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    assert [row["source"] for row in level_one(tables.by_source)] == [
        "wikipedia",
        "website",
    ]


def test_every_level_of_the_legend_is_scored(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    assert sorted(set(tables.by_source["level"].to_list())) == [1, 2, 3]


def test_a_flat_legend_is_scored_at_one_level() -> None:
    flat = load_legend(worldcover_table())
    rows = pl.DataFrame({"id": ["a"], "gold_identifiers": [["CROPLAND"]], "predicted": [["CROPLAND"]]})

    tables = breakdown(rows, None, SOURCES, flat)

    assert tables.by_source["level"].to_list() == [1]
    assert tables.gold_labels["level"].to_list() == [1, 1]


def test_neighbours_are_sliced_per_k(legend: Legend) -> None:
    tables = breakdown(model_rows(), knn_rows(), SOURCES, legend)

    knn = level_one(tables.by_source, method="knn")
    assert [(row["k"], row["source"], row["texts"]) for row in knn] == [
        (1, "website", 1),
        (1, "wikipedia", 1),
        (5, "website", 1),
        (5, "wikipedia", 1),
    ]
    at_five = level_one(tables.by_source, method="knn", k=5, source="wikipedia")[0]
    assert at_five["micro_f1"] == 0.0


def test_gold_counts_every_class_a_text_holds(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    gold = level_one(tables.gold_labels, sample="model", source="all")
    assert [(row["identifier"], row["name"], row["texts"], row["share"]) for row in gold] == [
        ("MA2", "Littoral", 2, 0.5),
        ("URBAN", "Urban", 2, 0.5),
    ]
    assert gold[0]["share_of_texts"] == pytest.approx(2 / 3)


def test_gold_is_counted_per_source_too(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    gold = level_one(tables.gold_labels, sample="model")
    assert [(row["source"], row["identifier"], row["texts"]) for row in gold] == [
        ("all", "MA2", 2),
        ("all", "URBAN", 2),
        ("wikipedia", "MA2", 2),
        ("wikipedia", "URBAN", 1),
        ("website", "URBAN", 1),
    ]
    wikipedia = level_one(tables.gold_labels, source="wikipedia")
    assert [row["share"] for row in wikipedia] == pytest.approx([2 / 3, 1 / 3])


def test_gold_is_given_at_finer_levels_too(legend: Legend) -> None:
    tables = breakdown(model_rows(), None, SOURCES, legend)

    finest = tables.gold_labels.filter(pl.col("level") == 3, pl.col("source") == "all")
    assert finest["identifier"].to_list() == ["MA211", "URBAN"]
    assert finest["name"].to_list() == ["Saltmarsh", "Urban"]


def test_neighbour_gold_is_their_test_set_once(legend: Legend) -> None:
    tables = breakdown(model_rows(), knn_rows(), SOURCES, legend)

    gold = level_one(tables.gold_labels, sample="knn", source="all")
    assert [(row["identifier"], row["texts"]) for row in gold] == [
        ("MA2", 1),
        ("URBAN", 1),
    ]


def test_a_text_without_a_source_is_refused(legend: Legend) -> None:
    with pytest.raises(ValueError, match="1 text has no source"):
        breakdown(model_rows(), None, SOURCES.head(2), legend)


def test_a_photo_source_is_its_platform() -> None:
    sources = photo_sources(pl.Series("id", ["flickr/12", "inaturalist/3"]))

    assert sources.to_dicts() == [
        {"id": "flickr/12", "source": "flickr"},
        {"id": "inaturalist/3", "source": "inaturalist"},
    ]


def test_tables_read_back_from_their_folder(tmp_path: Path, legend: Legend) -> None:
    tables = breakdown(model_rows(), knn_rows(), SOURCES, legend)

    written = write_breakdown(tmp_path, tables)
    read = read_breakdown(tmp_path)

    assert written == [tmp_path / BY_SOURCE, tmp_path / GOLD_LABELS]
    assert read is not None
    assert read.by_source.equals(tables.by_source)
    assert read.gold_labels.equals(tables.gold_labels)


def test_a_folder_without_tables_has_no_breakdown(tmp_path: Path) -> None:
    assert read_breakdown(tmp_path) is None


def test_answers_are_read_with_the_neighbours_when_there_are(tmp_path: Path) -> None:
    model_rows().with_columns(text=pl.lit("t")).write_parquet(tmp_path / "p.parquet")

    model, knn = read_answers(tmp_path / "p.parquet", tmp_path / "knn.parquet")
    assert knn is None
    assert model.columns == ["id", "gold_identifiers", "predicted"]

    knn_rows().write_parquet(tmp_path / "knn.parquet")
    _, knn = read_answers(tmp_path / "p.parquet", tmp_path / "knn.parquet")
    assert knn is not None
    assert knn.height == 4
