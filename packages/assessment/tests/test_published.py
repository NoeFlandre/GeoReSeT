"""The published-pool commands' local steps: shared scores, landscape tables, photo scores."""

import json
from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment.cli import published
from georeset_corpus_assessment.cli.files import published_record
from georeset_corpus_assessment.landscape import read_landscape
from georeset_corpus_assessment.layout import KNN_DIR, LLM_DIR, LLM_PREDICTIONS, PREDICTIONS
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.record import RunRecord
from georeset_corpus_assessment.shared import SHARED_SCORES, read_shared


def _pool(folder: Path, ids: list[str], hits: set[str], *, knn: bool = False) -> Path:
    """Write a published pool: its summary and answers (right for ``hits``, wrong otherwise)."""
    (folder / KNN_DIR).mkdir(parents=True)
    (folder / LLM_DIR).mkdir()
    (folder / "summary.json").write_text(json.dumps({"landuse": "yes", "task": "eunis"}), encoding="utf-8")
    answers = pl.DataFrame(
        {
            "id": ids,
            "gold_identifiers": [["MA211"] if i in hits else ["URBAN"] for i in ids],
            "predicted": [["MA211"]] * len(ids),
        }
    )
    answers.write_parquet(folder / LLM_PREDICTIONS)
    if knn:
        answers.with_columns(k=pl.lit(1)).write_parquet(folder / KNN_DIR / PREDICTIONS)
    return folder


def test_published_record_reads_the_summary_with_its_defaults(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"landuse": "no"}', encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="no", task="eunis", unit="sentence")


def test_a_shared_pair_is_scored_on_the_sentences_both_pools_hold(tmp_path: Path, legend: Legend) -> None:
    lfm = _pool(tmp_path / "lfm3_vl", ["a", "b", "c"], hits={"a"}, knn=True)
    gemma = _pool(tmp_path / "gemma4", ["b", "c", "d"], hits={"b", "c"})

    written = published._write_shared_pair([lfm, gemma], {"eunis": legend})

    lfm_scores, gemma_scores = (read_shared(folder) for folder in (lfm, gemma))
    assert written == [lfm / SHARED_SCORES, gemma / SHARED_SCORES]
    assert lfm_scores is not None
    assert gemma_scores is not None
    assert set(lfm_scores["texts"].to_list()) == set(gemma_scores["texts"].to_list()) == {2}
    assert set(lfm_scores["method"].to_list()) == {"model", "knn"}
    assert set(gemma_scores["method"].to_list()) == {"model"}


def test_every_photo_pool_gets_its_landscape_tables(
    tmp_path: Path, legend: Legend, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [f"flickr/{index}" for index in range(6)]
    monkeypatch.setattr(published, "PHOTO_POOLS", ("eunis/photos/gemma4",))
    folder = _pool(tmp_path / "eunis" / "photos" / "gemma4", ids, hits=set(ids[:3]))
    scores = pl.DataFrame({"id": ids, "score": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]})

    written = published._write_landscapes(tmp_path, scores, {"eunis": legend})

    assert written
    assert all(path.is_relative_to(folder) for path in written)
    assert read_landscape(folder) is not None


def test_photo_scores_keep_only_the_wanted_photos_of_every_shard(tmp_path: Path) -> None:
    for index, (platform, photo_id, score) in enumerate([("flickr", 1, 0.5), ("mapillary", 2, 0.25)]):
        shard = tmp_path / "scores" / platform / f"part-{index}.parquet"
        shard.parent.mkdir(parents=True)
        pl.DataFrame(
            {"platform": [platform, platform], "photo_id": [photo_id, 99], "score_landscape": [score, 1.0]}
        ).write_parquet(shard)

    scores = published._photo_scores(tmp_path, pl.Series(["flickr/1", "mapillary/2", "flickr/7"]))

    assert scores.to_dicts() == [{"id": "flickr/1", "score": 0.5}, {"id": "mapillary/2", "score": 0.25}]
