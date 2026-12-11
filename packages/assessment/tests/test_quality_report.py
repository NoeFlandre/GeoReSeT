from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment.quality import METRICS
from georeset_corpus_assessment.quality_figures import FIGURES
from georeset_corpus_assessment.quality_report import summarise, write_report


def _scores() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "dataset": ["corpus"] * 5 + ["captions-gemma4"],
            "source": ["wikipedia"] * 3 + ["website"] * 2 + ["flickr"],
            "language": ["eng_Latn"] * 3 + ["fra_Latn", "cmn_Hani", "eng_Latn"],
            "words": [10, 20, 30, 40, None, 50],
            "sentences": [1, 2, 3, 4, 2, 1],
            "mtld": [40.0, 60.0, 80.0, 100.0, None, 30.0],
            "duplicate_trigram_fraction": [0.0, 0.2, 0.4, 0.6, None, 0.0],
            "language_confidence": [0.9, 0.8, 0.7, 0.6, 0.5, 0.99],
        }
    )


def test_summarise_reports_median_and_quartiles_by_source() -> None:
    summary = summarise(_scores(), "source")
    row = summary.filter(
        (pl.col("dataset") == "corpus") & (pl.col("group") == "wikipedia") & (pl.col("metric") == "words")
    ).row(0, named=True)
    assert row["dimension"] == "source"
    assert row["n"] == 3
    assert row["median"] == pytest.approx(20.0)
    assert row["q25"] == pytest.approx(15.0)
    assert row["q75"] == pytest.approx(25.0)


def test_summarise_skips_missing_values_and_reports_no_median_for_them() -> None:
    summary = summarise(_scores(), "language")
    row = summary.filter((pl.col("group") == "cmn_Hani") & (pl.col("metric") == "words")).row(0, named=True)
    assert row["n"] == 0
    assert row["median"] is None


def test_summarise_has_one_row_per_group_and_metric() -> None:
    summary = summarise(_scores(), "source")
    assert summary.height == 3 * len(METRICS)
    assert set(summary["metric"].to_list()) == set(METRICS)


def test_write_report_writes_the_summary_table_and_the_four_figures(
    tmp_path: Path,
) -> None:
    paths = write_report(_scores(), tmp_path)

    summary = pl.read_csv(tmp_path / "summary.csv")
    assert set(summary["dimension"].to_list()) == {"source", "language"}
    assert [path.name for path in paths] == ["summary.csv", *FIGURES]
