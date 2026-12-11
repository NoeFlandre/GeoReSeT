import io
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.configs import TAGS, folder, kind, listing, tagged, tagged_operations


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("eunis/sentences/yes/lfm/predictions.parquet", "predictions"),
        ("eunis/sentences/translated/gemma/predictions.parquet", "translated-predictions"),
        ("worldcover/photos/gemma/predictions.parquet", "predictions"),
        ("eunis/sentences/no/lfm/knn/neighbours.parquet", "knn-neighbours"),
        ("eunis/sentences/matched/lfm/knn_places/metrics.parquet", "places-metrics"),
        ("eunis/photos/lfm/landscape/classes.parquet", "landscape-classes"),
        ("worldcover/sentences/translated/lfm/knn/languages.parquet", "languages-knn"),
        ("eunis/sentences/yes/lfm/knn_geo/gap.parquet", None),
        ("eunis/sentences/yes/lfm/filters/rerun.parquet", None),
        ("eunis/sentences/yes/lfm/summary.json", None),
        ("quality/summary.parquet", None),
        ("eunis/sentences/maybe/lfm/predictions.parquet", None),
    ],
)
def test_kind_is_the_config_of_a_folder_table(path: str, expected: str | None) -> None:
    assert kind(path) == expected


SUMMARY = {
    "labelling_round": "gemma4-e4b-p2fb4856",
    "captioner": "lfm",
    "source_revision": "2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e",
    "model": "Qwen/Qwen3.5-9B",
    "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}


def test_tagged_leads_with_the_inputs_of_its_folder_and_keeps_the_table() -> None:
    frame = pl.DataFrame({"id": ["a", "b"], "k": [1, 2]})
    path = "worldcover/sentences/no/gemma/knn/metrics.parquet"
    rows = tagged(frame, path, SUMMARY)
    assert rows.columns == [*TAGS, "id", "k"]
    assert rows.row(0, named=True) == {
        "task": "worldcover",
        "unit": "sentences",
        "pool": "no",
        "labelling_round": "gemma4-e4b-p2fb4856",
        "captioner": None,
        "source_dataset": settings.SOURCE_DATASET,
        "source_revision": "2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e",
        "llm": "Qwen/Qwen3.5-9B",
        "llm_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "id": "a",
        "k": 1,
    }
    assert rows.drop(TAGS).equals(frame)
    assert tagged(rows, path, SUMMARY).equals(rows)


def test_tagged_photo_tables_name_their_captioner_and_a_photo_revision_that_exists() -> None:
    summary = {**SUMMARY, "source_revision": "67fb36de102a1f0c49e1a011dafeb5fde3a30795"}
    rows = tagged(pl.DataFrame({"id": ["a"]}), "eunis/photos/lfm/metrics.parquet", summary)
    assert rows.schema["pool"] == pl.String
    assert rows.row(0, named=True) | {"llm": "", "llm_revision": ""} == {
        "task": "eunis",
        "unit": "photos",
        "pool": None,
        "labelling_round": None,
        "captioner": "lfm",
        "source_dataset": settings.PHOTO_DATASET,
        "source_revision": settings.PHOTO_DATASET_REVISION,
        "llm": "",
        "llm_revision": "",
        "id": "a",
    }


def test_tagged_keeps_a_table_no_config_lists() -> None:
    frame = pl.DataFrame({"pool": ["x"]})
    assert tagged(frame, "eunis/sentences/yes/lfm/filters/rerun.parquet", SUMMARY) is frame
    assert tagged(frame, "legend.parquet", SUMMARY) is frame


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("eunis/sentences/yes/lfm/knn/metrics.parquet", "eunis/sentences/yes/lfm"),
        ("eunis/photos/gemma/predictions.parquet", "eunis/photos/gemma"),
        ("eunis/sentences/yes/lfm/knn_geo/gap.parquet", None),
    ],
)
def test_folder_of_a_listed_table(path: str, expected: str | None) -> None:
    assert folder(path) == expected


def test_listing_gives_one_config_per_kind_in_order_and_predictions_is_the_default() -> None:
    paths = [
        "eunis/sentences/yes/lfm/metrics.parquet",
        "eunis/photos/gemma/predictions.parquet",
        "eunis/sentences/yes/lfm/predictions.parquet",
        "eunis/sentences/yes/lfm/knn_geo/gap.parquet",
        "README.md",
    ]
    assert listing(paths) == (
        "- config_name: predictions\n"
        "  data_files:\n"
        "  - eunis/photos/gemma/predictions.parquet\n"
        "  - eunis/sentences/yes/lfm/predictions.parquet\n"
        "  default: true\n"
        "- config_name: metrics\n"
        "  data_files:\n"
        "  - eunis/sentences/yes/lfm/metrics.parquet\n"
    )


def test_listing_without_folder_tables_is_empty() -> None:
    assert listing(["README.md"]) == ""


def test_listing_marks_no_default_without_predictions() -> None:
    assert "default" not in listing(["eunis/sentences/translated/lfm/predictions.parquet"])


def test_tagged_operations_tag_the_uploads_of_listed_tables_only(tmp_path: Path) -> None:
    table = tmp_path / "metrics.parquet"
    pl.DataFrame({"k": [1]}).write_parquet(table)
    asked: list[str] = []

    def summary_of(where: str) -> dict[str, str]:
        asked.append(where)
        return SUMMARY

    readme = CommitOperationAdd("README.md", b"card")
    gone = CommitOperationDelete("old.parquet")
    other = CommitOperationAdd("eunis/sentences/yes/lfm/filters/rerun.parquet", str(table))
    listed = CommitOperationAdd("eunis/sentences/yes/lfm/metrics.parquet", str(table))
    out = tagged_operations([readme, gone, other, listed], summary_of)
    assert out[:3] == [readme, gone, other]
    assert asked == ["eunis/sentences/yes/lfm"]
    assert isinstance(out[3], CommitOperationAdd)
    assert out[3].path_in_repo == listed.path_in_repo
    assert isinstance(out[3].path_or_fileobj, bytes)
    rows = pl.read_parquet(io.BytesIO(out[3].path_or_fileobj))
    assert rows.columns == [*TAGS, "k"]
