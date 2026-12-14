"""The published-pool commands' local steps."""

from pathlib import Path

import polars as pl

from georeset_corpus_assessment.cli.files import knn_pool, published_record
from georeset_corpus_assessment.record import RunRecord


def test_published_record_reads_the_summary_with_its_defaults(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"landuse": "no"}', encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="no", task="eunis", unit="sentence")


def test_published_record_keeps_the_task_and_unit_the_summary_names(tmp_path: Path) -> None:
    summary = '{"landuse": "yes", "task": "worldcover", "unit": "photo"}'
    (tmp_path / "summary.json").write_text(summary, encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="yes", task="worldcover", unit="photo")


def test_the_neighbour_pool_is_the_pool_file_else_the_sample(tmp_path: Path) -> None:
    pl.DataFrame({"id": [1, 2], "text": ["a", "b"]}).write_parquet(tmp_path / "order.parquet")

    assert knn_pool(tmp_path, ["id"]).to_dict(as_series=False) == {"id": [1, 2]}

    pl.DataFrame({"id": [3], "text": ["c"]}).write_parquet(tmp_path / "pool.parquet")

    assert knn_pool(tmp_path).to_dict(as_series=False) == {"id": [3], "text": ["c"]}
