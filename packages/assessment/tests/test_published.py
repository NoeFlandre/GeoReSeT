"""The published-pool commands' local steps."""

from pathlib import Path

from georeset_corpus_assessment.cli.files import published_record
from georeset_corpus_assessment.record import RunRecord


def test_published_record_reads_the_summary_with_its_defaults(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"landuse": "no"}', encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="no", task="eunis", unit="sentence")
