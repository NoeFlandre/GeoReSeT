"""``harmonise``: the one-off move of the published dataset to the #273 names (v2.0)."""

import json

import polars as pl
import pytest

from georeset_corpus_assessment import harmonise


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("eunis/sentences/yes/lfm/knn/metrics.parquet", "eunis/sentences/yes/lfm25/knn/metrics.parquet"),
        (
            "worldcover/sentences/translated/gemma/README.md",
            "worldcover/sentences/translated/gemma4/README.md",
        ),
        ("eunis/photos/lfm/summary.json", "eunis/photos/lfm3_vl/summary.json"),
        ("worldcover/photos/gemma/assets/worldmap.png", "worldcover/photos/gemma4/assets/worldmap.png"),
        ("quality/captions-lexical-diversity.png", "quality/captions_lexical_diversity.png"),
        ("assets/landscape_classes.png", "assets/landscape_classes.png"),
        ("README.md", "README.md"),
    ],
)
def test_new_path(old, new):
    assert harmonise.new_path(old) == new


def test_text_renames_paths_configs_and_columns():
    old = (
        "- config_name: knn-metrics\n  data_files: eunis/sentences/*/lfm/knn/metrics.parquet\n"
        "See `eunis/photos/lfm` and ![](quality/corpus-length.png); "
        "columns `llm` and `llm_revision`.\n"
        "- config_name: location-eunis-gap\n| captions-gemma | flickr |\n"
    )
    assert harmonise.text(old) == (
        "- config_name: knn_metrics\n  data_files: eunis/sentences/*/lfm25/knn/metrics.parquet\n"
        "See `eunis/photos/lfm3_vl` and ![](quality/corpus_length.png); "
        "columns `model` and `model_revision`.\n"
        "- config_name: location_eunis_gap\n| captions-gemma4 | flickr |\n"
    )


def test_table_keeps_one_model_column_and_one_source_revision():
    old = pl.DataFrame(
        {
            "task": ["eunis"],
            "captioner": ["lfm"],
            "source_revision": ["f5e6790"],
            "llm": ["Qwen/Qwen3.5-9B"],
            "llm_revision": ["c202236"],
            "id": ["a"],
            "model_id": ["Qwen/Qwen3.5-9B"],
            "model_revision": ["c202236"],
            "dataset_revision": ["67fb36d"],
            "seed": [42],
        }
    )
    new = harmonise.table(old)
    assert new.columns == ["task", "captioner", "source_revision", "model", "model_revision", "id", "seed"]
    assert new.row(0) == ("eunis", "lfm3_vl", "f5e6790", "Qwen/Qwen3.5-9B", "c202236", "a", 42)


def test_table_without_tags_is_unchanged():
    frame = pl.DataFrame({"id": ["a"], "k": [1]})
    assert harmonise.table(frame).equals(frame)


def test_sentence_captioner_column_left_alone_when_empty():
    frame = pl.DataFrame(
        {"captioner": [None], "llm": ["m"], "llm_revision": ["r"]}, schema_overrides={"captioner": pl.String}
    )
    assert harmonise.table(frame)["captioner"].to_list() == [None]


def test_summary_names_the_captioner_by_alias():
    assert harmonise.summary({"captioner": "gemma", "model": "m"}) == {"captioner": "gemma4", "model": "m"}
    assert harmonise.summary({"labelling_round": "lfm25-dspark-p2fb4856"}) == {
        "labelling_round": "lfm25-dspark-p2fb4856"
    }


def test_quality_summary_names_datasets_by_alias():
    old = "dataset,n\ncaptions-gemma,1\ncaptions-lfm,2\ncorpus,3\n"
    assert harmonise.quality_csv(old) == "dataset,n\ncaptions-gemma4,1\ncaptions-lfm3_vl,2\ncorpus,3\n"


def test_migrate_writes_the_new_tree(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    folder = old / "eunis" / "photos" / "lfm"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"captioner": "lfm"}), encoding="utf-8")
    pl.DataFrame({"llm": ["m"], "llm_revision": ["r"], "lat": [1.0], "lon": [2.0]}).write_parquet(
        folder / "predictions.parquet"
    )
    (old / "README.md").write_text("`llm`\n", encoding="utf-8")
    (old / ".gitattributes").write_text("*.parquet filter=lfs\n", encoding="utf-8")
    (old / "quality").mkdir()
    (old / "quality" / "corpus-length.png").write_bytes(b"\x89PNG")
    (old / "quality" / "summary.csv").write_text("dataset,n\ncaptions-lfm,1\n", encoding="utf-8")
    harmonise.migrate(old, new)
    moved = new / "eunis" / "photos" / "lfm3_vl"
    assert json.loads((moved / "summary.json").read_text(encoding="utf-8")) == {"captioner": "lfm3_vl"}
    assert pl.read_parquet(moved / "predictions.parquet").columns == ["model", "model_revision", "lat", "lon"]
    assert (new / "README.md").read_text(encoding="utf-8") == "`model`\n"
    assert (new / ".gitattributes").exists()
    assert (new / "quality" / "corpus_length.png").read_bytes() == b"\x89PNG"
    assert (new / "quality" / "summary.csv").read_text(encoding="utf-8") == "dataset,n\ncaptions-lfm3_vl,1\n"
    assert not (new / "eunis" / "photos" / "lfm").exists()
