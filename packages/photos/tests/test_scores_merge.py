"""The one-off merge of each platform's score files into one."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos.scores_merge import by_source, merged, run

FOOTER = {b"model": b"google/siglip2", b"code_commit": b"abc"}


def scores(ids: list[str], footer: dict[bytes, bytes] = FOOTER) -> pa.Table:
    table = pa.table(
        {"platform": ["flickr"] * len(ids), "photo_id": ids, "score_landscape": [0.5] * len(ids)}
    )
    return table.replace_schema_metadata(footer)


def test_by_source_lists_each_platform_in_name_order_and_skips_merged_ones() -> None:
    files = [
        "scores/flickr/shards-00047-00091.parquet",
        "scores/flickr/shards-00000-00046.parquet",
        "scores/iwildcam/train-00000-of-00001.parquet",
        "embeddings/flickr/shards-00000-00046.parquet",
    ]
    assert by_source(files) == {
        "flickr": ["scores/flickr/shards-00000-00046.parquet", "scores/flickr/shards-00047-00091.parquet"]
    }


def test_merged_keeps_the_rows_in_order_and_the_shared_footer() -> None:
    table = merged([scores(["1", "2"]), scores(["3"])])
    assert table.column("photo_id").to_pylist() == ["1", "2", "3"]
    assert table.schema.metadata == FOOTER


def test_merged_refuses_files_with_different_footers() -> None:
    with pytest.raises(ValueError, match="different footers"):
        merged([scores(["1"]), scores(["2"], {**FOOTER, b"code_commit": b"def"})])


def test_run_commits_one_file_per_platform_and_deletes_the_old_ones(tmp_path, hub_root) -> None:
    root = tmp_path / "in"
    olds = ["scores/flickr/shards-00000-00046.parquet", "scores/flickr/shards-00047-00091.parquet"]
    for n, path in enumerate(olds):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(scores([str(n)]), root / path)
        (hub_root / path).parent.mkdir(parents=True, exist_ok=True)
        (hub_root / path).write_bytes((root / path).read_bytes())
    fake = FakeHub(hub_root)

    assert run(fake, root, olds, tmp_path / "out", "refs/pr/6") == {"flickr": 2}

    written = pq.read_table(hub_root / "scores/flickr/train-00000-of-00001.parquet")
    assert written.column("photo_id").to_pylist() == ["0", "1"]
    assert written.schema.metadata == FOOTER
    assert fake.deletes == olds
    assert fake.revisions == ["refs/pr/6"]
