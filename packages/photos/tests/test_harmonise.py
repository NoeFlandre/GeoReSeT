"""The one-off move to v4.0: what moves, what is rewritten, and how."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub
from georeset_common.layout import read_provenance

from georeset_photos import caption_embed, embed, harmonise


def test_model_folders_and_maps_take_the_alias_and_the_rest_stays():
    assert harmonise.new_path("captions/gemma-4-E4B-it/flickr/shards-00000-00009.parquet") == (
        "captions/gemma4/flickr/shards-00000-00009.parquet"
    )
    assert harmonise.new_path("caption_embeddings/LFM3-VL-2B/x/shard-00001.parquet") == (
        "caption_embeddings/lfm3_vl/x/shard-00001.parquet"
    )
    assert (
        harmonise.new_path("assets/captions_lfm_pca_flickr.png") == "assets/captions_lfm3_vl_pca_flickr.png"
    )
    assert harmonise.new_path("assets/captions_gemma_pca_x.json") == "assets/captions_gemma4_pca_x.json"
    for same in ("data/flickr/shard-00000.parquet", "embeddings/a/shards-00000-00001.parquet", "README.md"):
        assert harmonise.new_path(same) == same


FILES = [
    "data/flickr/shard-00000.parquet",
    "embeddings/flickr/shards-00000-00001.parquet",
    "scores/flickr/shards-00000-00001.parquet",
    "captions/gemma-4-E4B-it/flickr/shard-00000.parquet",
    "caption_embeddings/gemma-4-E4B-it/flickr/shard-00000.parquet",
    "caption_embeddings/LFM3-VL-2B/flickr/shard-00000.parquet",
    "assets/captions_gemma_pca_flickr.png",
    "flags/flickr/shards-00000-00001.parquet",
]


def test_captions_and_maps_move_without_being_read():
    assert harmonise.moves(FILES) == [
        ("captions/gemma-4-E4B-it/flickr/shard-00000.parquet", "captions/gemma4/flickr/shard-00000.parquet"),
        ("assets/captions_gemma_pca_flickr.png", "assets/captions_gemma4_pca_flickr.png"),
    ]


def test_vectors_and_scores_are_rewritten_one_model_folder_at_a_time():
    assert harmonise.groups(FILES) == {
        "caption_embeddings/LFM3-VL-2B": ["caption_embeddings/LFM3-VL-2B/flickr/shard-00000.parquet"],
        "caption_embeddings/gemma-4-E4B-it": ["caption_embeddings/gemma-4-E4B-it/flickr/shard-00000.parquet"],
        "embeddings": ["embeddings/flickr/shards-00000-00001.parquet"],
        "scores": ["scores/flickr/shards-00000-00001.parquet"],
    }


def test_a_vectors_file_gets_the_vector_column_and_its_models_footer(tmp_path):
    old = "caption_embeddings/gemma-4-E4B-it/flickr/shard-00000.parquet"
    source = pa.table(
        {"platform": ["flickr"], "photo_id": ["1"], "embedding": [[0.5, 0.5]]},
        metadata={b"normalised": b"true"},
    )
    (tmp_path / "in" / old).parent.mkdir(parents=True)
    pq.write_table(source, tmp_path / "in" / old)
    [(local, path)] = harmonise.rewrite([old], tmp_path / "in", tmp_path / "out")
    assert path == "caption_embeddings/gemma4/flickr/shard-00000.parquet"
    written = pq.read_table(local)
    assert written.column_names == ["platform", "photo_id", "vector"]
    assert written["vector"].to_pylist() == [[0.5, 0.5]]
    assert read_provenance(written.schema.metadata) == {
        "model": caption_embed.MODEL,
        "model_revision": caption_embed.REVISION,
        "code_commit": "0123abc",
        "normalised": "true",
    }
    assert harmonise.moved_away([(local, path)], [old]) == [old]


def test_a_scores_file_keeps_its_columns_and_names_the_image_model():
    scores = pa.table({"platform": ["a"], "photo_id": ["1"], "score_landscape": [0.5]})
    written = harmonise.table("scores/a/shard-00000.parquet", scores)
    assert written.column_names == scores.column_names
    assert read_provenance(written.schema.metadata)["model_revision"] == embed.REVISION
    assert (
        harmonise.moved_away([(Path("x"), "scores/a/shard-00000.parquet")], ["scores/a/shard-00000.parquet"])
        == []
    )


def test_a_move_copies_on_the_hub_then_deletes_the_old_file(hub_root):
    hub = FakeHub(hub_root, {})
    (hub_root / "captions/gemma-4-E4B-it/a").mkdir(parents=True)
    (hub_root / "captions/gemma-4-E4B-it/a/shard-00000.parquet").write_bytes(b"rows")
    pairs = harmonise.moves(["captions/gemma-4-E4B-it/a/shard-00000.parquet"])
    harmonise.hub.move(hub, pairs, "move")
    assert hub.list_repo_files(hub.repo, repo_type="dataset") == ["captions/gemma4/a/shard-00000.parquet"]
    assert (hub_root / "captions/gemma4/a/shard-00000.parquet").read_bytes() == b"rows"
