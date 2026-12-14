"""The shared Hub reads and the summary reader of commits, with the Hub calls replaced."""

import json
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.cli import hub_io


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Two source files, served by a stand-in for the paced Hub download."""
    files = {
        "data/a.parquet": pl.DataFrame({"id": ["a1", "a2"], "text": ["one", "two"], "x": [1, 2]}),
        "data/b.parquet": pl.DataFrame({"id": ["b1"], "text": ["three"], "x": [3]}),
    }
    paths = {}
    for name, frame in files.items():
        paths[name] = tmp_path / name
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(paths[name])
    monkeypatch.setattr(hub_io, "_hub_file", lambda name, _revision: str(paths[name]))
    return paths


def test_read_source_reads_the_columns_of_every_file_then_deletes_them(downloads: dict[str, Path]) -> None:
    table = hub_io.read_source(list(downloads), ["id", "text"])

    assert table.to_dict(as_series=False) == {"id": ["a1", "a2", "b1"], "text": ["one", "two", "three"]}
    assert not any(path.exists() for path in downloads.values())


def test_kept_rows_returns_the_wanted_rows_then_deletes_the_file(downloads: dict[str, Path]) -> None:
    rows = hub_io.kept_rows("data/a.parquet", "rev", "id", pl.Series(["a2", "zz"]))

    assert rows.to_dict(as_series=False) == {"id": ["a2"], "text": ["two"], "x": [2]}
    assert not downloads["data/a.parquet"].exists()


def test_summary_reader_prefers_the_uploaded_summary_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub, "download", pytest.fail)
    summary = {"model": "m", "model_revision": "r"}
    operations = [
        CommitOperationAdd("eunis/a/summary.json", json.dumps(summary).encode()),
        CommitOperationDelete("eunis/a/old.parquet"),
    ]

    assert hub_io.summary_reader(operations, "parent")("eunis/a") == summary


def test_summary_reader_reads_an_uploaded_summary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub, "download", pytest.fail)
    path = tmp_path / "summary.json"
    path.write_text('{"model": "m"}', encoding="utf-8")

    reader = hub_io.summary_reader([CommitOperationAdd("eunis/a/summary.json", str(path))], None)

    assert reader("eunis/a") == {"model": "m"}


def test_summary_reader_falls_back_to_the_summary_at_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "summary.json"
    path.write_text('{"model": "hub"}', encoding="utf-8")
    asked: list[tuple[str, str, str | None]] = []

    def download(repo: str, name: str, *, revision: str | None) -> Path:
        asked.append((repo, name, revision))
        return path

    monkeypatch.setattr(hub, "download", download)

    assert hub_io.summary_reader([], "parent")("eunis/b") == {"model": "hub"}
    assert asked == [(settings.RESULTS_DATASET, "eunis/b/summary.json", "parent")]


@pytest.fixture
def shapes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Polygon shapes published at the pinned corpus revision only; returns the revisions read."""
    table = pl.DataFrame({"polygon_id": ["way/1", "way/2"], "geometry": [b"a", b"b"], "x": [1, 2]})
    read: list[str] = []

    def files(prefix: str, revision: str) -> list[str]:
        return [f"{prefix}part-0.parquet"] if revision == settings.SOURCE_DATASET_REVISION else []

    def kept(_name: str, revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
        read.append(revision)
        return table.filter(pl.col(key).is_in(wanted.implode()))

    monkeypatch.setattr(hub_io, "source_files", files)
    monkeypatch.setattr(hub_io, "kept_rows", kept)
    return read


def test_polygon_shapes_fall_back_to_the_pinned_revision_when_one_has_none(shapes: list[str]) -> None:
    found = hub_io.polygon_shapes(pl.Series(["way/2"]), "older")

    assert found.to_dict(as_series=False) == {"polygon_id": ["way/2"], "geometry": [b"b"]}
    assert shapes == [settings.SOURCE_DATASET_REVISION]


def test_polygon_shapes_refuse_a_sample_with_missing_polygons(shapes: list[str]) -> None:
    with pytest.raises(ValueError, match="1 of 2 polygons"):
        hub_io.polygon_shapes(pl.Series(["way/1", "way/9"]), settings.SOURCE_DATASET_REVISION, complete=True)
