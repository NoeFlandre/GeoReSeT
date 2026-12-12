import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos import columns, hub
from georeset_photos.schema import SCHEMA

OLD_FEATURES = {"huggingface": json.dumps({"info": {"features": {"origin": {"_type": "Value"}}}})}


def _shard() -> pa.Table:
    """A data shard as published up to v4.0: the four dropped columns, local paths, countries by name."""
    return pa.table(
        {
            "image": pa.array(
                [{"bytes": b"a", "path": "a.jpg"}, {"bytes": b"b", "path": "b.jpg"}, None],
                SCHEMA.field("image").type,
            ),
            "origin": ["raw", "cluster_sample", "raw"],
            "platform": ["wikimedia", "mapillary", "iwildcam"],
            "photo_id": ["5", "77", "c1"],
            "status": ["ok", "ok", "http_404"],
            "url": ["/home/a/5.jpg", "https://cdn/77.jpg?oe=6AFA944C", "/home/a/c1.jpg"],
            "fetch_url": [None, "https://cdn/77.jpg?oe=6AFA944C", None],
            "bytes": pa.array([1, 1, None], pa.int64()),
            "lat": [5.0, 50.0, 2.0],
            "lon": [5.0, 50.0, 2.0],
            "captured_at": ["2010", "2011", "2012"],
            "license": ["CC BY 4.0", "CC BY-SA 4.0", "CC0"],
            "country": ["Test", None, "Test"],
            "continent": ["europe", None, "europe"],
            "scene_id": pa.array([1, None, 3], pa.int32()),
            "cluster_id": pa.array([None, 9, None], pa.int64()),
            "url_expires": [None, "6AFA944C", None],
        }
    ).replace_schema_metadata(OLD_FEATURES)


def test_clean_drops_the_four_columns_and_takes_the_dataset_schema():
    out, _ = columns.clean(_shard(), SCHEMA)
    assert out.schema.equals(SCHEMA, check_metadata=True)


def test_clean_gives_public_links_and_places_every_photo():
    out, _ = columns.clean(_shard(), SCHEMA)
    assert out["url"].to_pylist() == [
        "https://upload.wikimedia.org/5.jpg",
        "https://www.mapillary.com/app/?pKey=77",
        None,
    ]
    assert out["country"].to_pylist() == ["Testland", None, "Testland"]
    assert out["continent"].to_pylist() == ["Europe", None, "Europe"]


def test_clean_keeps_every_other_column_as_it_was():
    old = _shard()
    out, _ = columns.clean(old, SCHEMA)
    for name in columns.kept(out.column_names):
        assert out[name].equals(old[name].cast(out.schema.field(name).type)), name


def test_clean_counts_the_values_it_changes():
    _, counts = columns.clean(_shard(), SCHEMA)
    assert counts == {"rows": 3, "url": 3, "country": 2, "continent": 2}


def test_clean_without_a_schema_keeps_the_types_of_the_index():
    index = _shard().drop_columns(["image"]).append_column("shard", pa.array(["s", "s", None]))
    out, _ = columns.clean(
        index.cast(
            pa.schema([f.with_type(pa.large_string()) if f.type == pa.string() else f for f in index.schema])
        )
    )
    assert "origin" not in out.column_names
    assert out.column_names[-1] == "shard"
    assert out.schema.field("url").type == pa.large_string()
    assert out.schema.metadata is None


def test_same_rows_refuses_a_table_whose_other_columns_changed():
    old = _shard()
    out, _ = columns.clean(old, SCHEMA)
    broken = out.set_column(out.schema.get_field_index("lat"), "lat", pa.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="lat"):
        columns.same_rows(old, broken)


def test_run_commits_each_cleaned_file_to_the_pull_request(tmp_path, hub_root):
    shard = tmp_path / "s.parquet"
    pq.write_table(_shard(), shard, compression="snappy")
    fake = FakeHub(
        hub_root, {"data/wikimedia/shard-00000.parquet": shard, "data/wikimedia/shard-00001.parquet": shard}
    )
    counts = columns.run(
        fake,
        fake,
        "data",
        revision=hub.Revision("abc1234"),
        pr="refs/pr/3",
        part=(0, 1),
        work=tmp_path / "work",
    )
    assert counts == {"files": 2, "rows": 6, "url": 6, "country": 4, "continent": 4}
    assert set(fake.revisions) == {"abc1234", "refs/pr/3"}
    written = pq.ParquetFile(hub_root / "data/wikimedia/shard-00000.parquet")
    assert written.schema_arrow.equals(SCHEMA, check_metadata=True)
    assert written.metadata.row_group(0).column(0).compression == "SNAPPY"
    assert not list((tmp_path / "work").rglob("*.parquet"))


def test_run_takes_only_the_files_of_its_part(tmp_path, hub_root):
    shard = tmp_path / "s.parquet"
    pq.write_table(_shard(), shard)
    fake = FakeHub(
        hub_root, {"data/wikimedia/shard-00000.parquet": shard, "data/wikimedia/shard-00001.parquet": shard}
    )
    counts = columns.run(
        fake, fake, "data", revision=hub.Revision("abc"), pr="refs/pr/3", part=(1, 2), work=tmp_path
    )
    assert counts["files"] == 1
    assert [path for path, _ in fake.uploads] == ["data/wikimedia/shard-00001.parquet"]


def test_same_rows_refuses_a_table_that_lost_rows():
    old = _shard()
    with pytest.raises(ValueError, match="3 rows became 2"):
        columns.same_rows(old, old.slice(0, 2))


def test_run_commits_a_part_in_few_large_commits(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(columns, "COMMIT_BYTES", 1)
    shard = tmp_path / "s.parquet"
    pq.write_table(_shard(), shard)
    fake = FakeHub(
        hub_root, {"data/wikimedia/shard-00000.parquet": shard, "data/wikimedia/shard-00001.parquet": shard}
    )
    columns.run(fake, fake, "data", revision=hub.Revision("abc"), pr="refs/pr/3", part=(0, 1), work=tmp_path)
    assert fake.revisions.count("refs/pr/3") == 2
