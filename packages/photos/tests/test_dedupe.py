"""The one-off: one row per stored photo in data/, by the index."""

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos import dedupe, hub

SHARD = "flickr/shard-00000.parquet"


def shard(ids: list[str]) -> pa.Table:
    return pa.table({"platform": ["flickr"] * len(ids), "photo_id": ids, "status": ["ok"] * len(ids)})


INDEX = pl.DataFrame(
    {
        "platform": ["flickr"] * 4,
        "photo_id": ["1", "2", "3", "4"],
        "status": ["ok", "ok", "http_404", "ok"],
        "shard": [SHARD, SHARD, SHARD, "flickr/shard-00001.parquet"],
    }
)


def test_stored_lists_the_stored_photos_of_each_shard() -> None:
    photos = dedupe.stored(INDEX)
    assert sorted(photos) == [SHARD, "flickr/shard-00001.parquet"]
    assert photos[SHARD]["photo_id"].to_list() == ["1", "2"]


def test_kept_drops_copies_dead_links_and_photos_of_other_shards_in_order() -> None:
    table = shard(["2", "3", "4", "1", "2"])
    out = dedupe.kept(table, dedupe.stored(INDEX)[SHARD])
    assert out.column("photo_id").to_pylist() == ["2", "1"]


def test_kept_refuses_a_shard_without_one_of_its_stored_photos() -> None:
    with pytest.raises(ValueError, match="1 stored photos are missing"):
        dedupe.kept(shard(["1"]), dedupe.stored(INDEX)[SHARD])


def test_off_names_the_shards_whose_rows_are_not_their_stored_photos() -> None:
    photos = dedupe.stored(INDEX)
    paths = [f"data/{SHARD}", "data/flickr/shard-00001.parquet", "data/flickr/shard-00002.parquet"]
    assert dedupe.off(paths, [2, 3, 0], photos) == ["data/flickr/shard-00001.parquet"]


def test_run_rewrites_only_the_shards_with_extra_rows_into_the_pull_request(tmp_path, hub_root) -> None:
    extra, exact = tmp_path / "extra.parquet", tmp_path / "exact.parquet"
    pq.write_table(shard(["1", "3", "2", "1"]), extra, compression="snappy")
    pq.write_table(shard(["4"]), exact)
    fake = FakeHub(hub_root, {f"data/{SHARD}": extra, "data/flickr/shard-00001.parquet": exact})

    counts = dedupe.run(
        fake, fake, INDEX, revision=hub.Revision("abc"), pr="refs/pr/6", part=(0, 1), work=tmp_path / "work"
    )

    assert counts == {"shards": 1, "dropped": 2}
    written = pq.ParquetFile(hub_root / f"data/{SHARD}")
    assert written.read().column("photo_id").to_pylist() == ["1", "2"]
    assert written.metadata.row_group(0).column(0).compression == "SNAPPY"
    assert "refs/pr/6" in fake.revisions
