"""The text quality section of the root card, and its splice into the live card."""

from pathlib import Path

import polars as pl
import pytest
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment.comparison import splice_quality
from georeset_corpus_assessment.publish import (
    legacy_deletions,
    quality_operations,
    stale_quality_deletions,
)
from georeset_corpus_assessment.quality import METRICS
from georeset_corpus_assessment.quality_figures import FIGURES
from georeset_corpus_assessment.quality_report import quality_section

SUMMARY_COLUMNS = [
    "dataset",
    "dimension",
    "group",
    "metric",
    "n",
    "median",
    "q25",
    "q75",
]


def _source_rows(
    dataset: str, source: str, n: int, medians: dict[str, float]
) -> list[tuple[str, str, str, str, int, float, float, float]]:
    return [(dataset, "source", source, metric, n, medians[metric], 0.0, 0.0) for metric in METRICS]


def test_quality_section_gives_medians_by_dataset_and_source() -> None:
    medians = {
        "words": 165.0,
        "sentences": 6.0,
        "mtld": 105.8,
        "duplicate_trigram_fraction": 0.0,
        "language_confidence": 0.9974,
    }
    summary = pl.DataFrame(
        _source_rows("captions-gemma4", "flickr", 3000, medians),
        schema=SUMMARY_COLUMNS,
        orient="row",
    )

    section = quality_section(summary)

    assert section.startswith("## Text quality\n")
    assert missing_legends(section) == []
    assert "| captions-gemma4 | flickr | 3,000 | 165 | 6 | 106 | 0.000 | 0.997 |" in section


def test_quality_section_links_the_summary_and_every_boxplot() -> None:
    medians = dict.fromkeys(METRICS, 1.0)
    summary = pl.DataFrame(
        _source_rows("corpus", "wikipedia", 3000, medians),
        schema=SUMMARY_COLUMNS,
        orient="row",
    )

    section = quality_section(summary)

    assert "(quality/summary.csv)" in section
    for name in FIGURES:
        assert f"](assets/quality/{name})" in section
    assert "![Corpus length](assets/quality/corpus_length.png)" in section


@pytest.mark.parametrize(
    ("readme", "expected"),
    [
        (
            (
                "## Pending\n\n- **Text quality audit:** scoring is running.\n"
                "- **Other run:** still to come.\n\n## Limitations\n\nmap\n"
            ),
            (
                "## Pending\n\n- **Other run:** still to come.\n\n"
                "## Text quality\n\nNew.\n\n## Limitations\n\nmap\n"
            ),
        ),
        (
            "## Pending\n\n## Text quality\n\nOld.\n\n## Limitations\n",
            "## Pending\n\n## Text quality\n\nNew.\n\n## Limitations\n",
        ),
        (
            (
                "## Results\n\nTable.\n\n## Text quality\n\nOld.\n\n"
                "## Pending\n\n- **Run:** later.\n\n## Limitations\n\nmap\n"
            ),
            (
                "## Results\n\nTable.\n\n## Pending\n\n- **Run:** later.\n\n"
                "## Text quality\n\nNew.\n\n## Limitations\n\nmap\n"
            ),
        ),
    ],
)
def test_splice_quality_adds_the_section_before_maps_once(readme: str, expected: str) -> None:
    assert splice_quality(readme, "## Text quality\n\nNew.\n\n") == expected


def test_splice_quality_refuses_a_card_without_a_limitations_section() -> None:
    with pytest.raises(ValueError, match="Limitations"):
        splice_quality("# Card\n", "## Text quality\n\nNew.\n\n")


def test_quality_files_are_kept_when_the_root_card_is_republished() -> None:
    deletions = legacy_deletions(["quality/summary.csv", "quality/boxplot-words.png"])

    assert deletions == []


def test_quality_operations_upload_the_summary_under_quality_and_the_figures_under_assets(
    tmp_path: Path,
) -> None:
    for name in ("summary.csv", *FIGURES, "scores.parquet"):
        (tmp_path / name).write_bytes(b"x")

    operations = quality_operations(tmp_path)

    assert [operation.path_in_repo for operation in operations] == [
        "quality/summary.csv",
        *(f"assets/quality/{name}" for name in FIGURES),
    ]


def test_stale_quality_files_are_deleted_and_current_ones_kept() -> None:
    existing = [
        "README.md",
        "assets/pipeline.png",
        "assets/quality/boxplot-words.png",
        "quality/corpus_length.png",
        "quality/summary.csv",
        "assets/quality/corpus_length.png",
    ]

    deletions = stale_quality_deletions(
        existing, keep=["quality/summary.csv", "assets/quality/corpus_length.png"]
    )

    assert [deletion.path_in_repo for deletion in deletions] == [
        "assets/quality/boxplot-words.png",
        "quality/corpus_length.png",
    ]
