import json
import re

import polars as pl
import pytest

from georeset.sources import extracts

SHA = {"a": "a" * 64, "b": "b" * 64}
SIZE = {"a": 10, "b": 20}
MTIME = {"a": 1_000, "b": 2_000}


def _index(path, names=("a", "b")):
    rows = [{"file": f"{n}-latest.osm.pbf", "size_bytes": SIZE[n], "sha256": SHA[n]} for n in names]
    pl.DataFrame(rows).write_csv(path)
    return path


def _description(sources, name, **source):
    record = {
        "started_at": "2026-07-28T08:23:22.693882+00:00",
        "completed_at": "2026-07-28T08:23:56.821447+00:00",
        "counts": {"included_rows": 149},
        "output": {"name": f"{name}-latest.parquet", "sha256": "d" * 64},
        "source": {
            "name": f"{name}-latest.osm.pbf",
            "sha256": SHA[name],
            "size_bytes": SIZE[name],
            "mtime_ns": MTIME[name],
        }
        | source,
    }
    folder = sources / "description" / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}-latest.manifest.json").write_text(json.dumps(record))


def _website(sources, names=("a", "b"), **changes):
    entries = [
        {
            "filename": f"{n}-latest.osm.pbf",
            "size_bytes": SIZE[n],
            "mtime_ns": MTIME[n],
            "public_shard_sha256": "w" * 64,
            "public_row_count": 993,
            "started_at": "2026-07-27T15:49:07+00:00",
            "finished_at": "2026-07-27T15:50:06+00:00",
        }
        | changes
        for n in names
    ]
    folder = sources / "website" / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sources.json").write_text(json.dumps(entries))


def _wiki(sources, names=("a", "b")):
    regions = {
        f"{n}-latest": {
            "source_pbf": f"{n}-latest.osm.pbf",
            "polygons_path": f"polygons/{n}-latest.parquet",
            "file_hashes": {f"polygons/{n}-latest.parquet": "k" * 64, "links/x.parquet": "0" * 64},
            "row_counts": {"polygons": 201, "links": 1806},
        }
        for n in names
    }
    folder = sources / "wiki" / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "processed_pbfs.json").write_text(json.dumps({"regions": regions}))


@pytest.fixture
def corpus(tmp_path):
    for name in ("a", "b"):
        _description(tmp_path / "corpus" / "sources", name)
    _website(tmp_path / "corpus" / "sources")
    _wiki(tmp_path / "corpus" / "sources")
    return tmp_path / "corpus"


def test_one_row_per_source_and_extract_with_the_same_columns(corpus, tmp_path):
    table = extracts.table(corpus, _index(tmp_path / "extracts.csv"))
    assert table.schema == extracts.SCHEMA
    assert table.select("source", "extract").rows() == [
        ("description", "a-latest"),
        ("description", "b-latest"),
        ("website", "a-latest"),
        ("website", "b-latest"),
        ("wiki", "a-latest"),
        ("wiki", "b-latest"),
    ]


def test_every_row_names_its_input_by_the_snapshot_hash(corpus, tmp_path):
    table = extracts.table(corpus, _index(tmp_path / "extracts.csv"))
    a = table.filter(pl.col("extract") == "a-latest")
    assert a["input_file"].unique().to_list() == ["a-latest.osm.pbf"]
    assert a["input_sha256"].unique().to_list() == [SHA["a"]]
    assert a["input_size_bytes"].unique().to_list() == [SIZE["a"]]
    assert a["input_matched_by"].to_list() == ["sha256", "size_mtime", "name"]


def test_each_source_reads_its_own_record(corpus, tmp_path):
    table = extracts.table(corpus, _index(tmp_path / "extracts.csv"))
    rows = {row["source"]: row for row in table.filter(pl.col("extract") == "a-latest").iter_rows(named=True)}
    assert rows["description"] | {"input_sha256": None} == {
        "source": "description",
        "extract": "a-latest",
        "input_file": "a-latest.osm.pbf",
        "input_sha256": None,
        "input_size_bytes": SIZE["a"],
        "input_matched_by": "sha256",
        "polygons_file": "sources/description/data/a-latest.parquet",
        "polygons_sha256": "d" * 64,
        "polygons": 149,
        "started_at": "2026-07-28T08:23:22.693882+00:00",
        "finished_at": "2026-07-28T08:23:56.821447+00:00",
        "manifest": "sources/description/manifests/a-latest.manifest.json",
    }
    website, wiki = rows["website"], rows["wiki"]
    assert (website["polygons_file"], website["polygons_sha256"], website["polygons"]) == (
        "sources/website/polygons/a-latest.parquet",
        "w" * 64,
        993,
    )
    assert (website["started_at"], website["finished_at"]) == (
        "2026-07-27T15:49:07+00:00",
        "2026-07-27T15:50:06+00:00",
    )
    assert website["manifest"] == "sources/website/manifests/sources.json"
    assert (wiki["polygons_file"], wiki["polygons_sha256"], wiki["polygons"]) == (
        "sources/wiki/polygons/a-latest.parquet",
        "k" * 64,
        201,
    )
    assert (wiki["started_at"], wiki["finished_at"]) == (None, None)
    assert wiki["manifest"] == "sources/wiki/manifests/processed_pbfs.json"


@pytest.mark.parametrize("field", ["sha256", "size_bytes"])
def test_a_description_input_that_is_not_the_snapshot_file_fails(corpus, tmp_path, field):
    _description(corpus / "sources", "a", **{field: {"sha256": "f" * 64, "size_bytes": 11}[field]})
    with pytest.raises(ValueError, match=re.escape("description: a-latest.osm.pbf")):
        extracts.table(corpus, _index(tmp_path / "extracts.csv"))


@pytest.mark.parametrize("change", [{"size_bytes": 11}, {"mtime_ns": 3}])
def test_a_website_input_that_is_not_the_snapshot_file_fails(corpus, tmp_path, change):
    _website(corpus / "sources", **change)
    with pytest.raises(ValueError, match=re.escape("website: a-latest.osm.pbf, b-latest.osm.pbf")):
        extracts.table(corpus, _index(tmp_path / "extracts.csv"))


def test_a_source_missing_an_extract_of_the_snapshot_fails(corpus, tmp_path):
    _wiki(corpus / "sources", names=("a",))
    with pytest.raises(ValueError, match=re.escape("wiki: b-latest.osm.pbf")):
        extracts.table(corpus, _index(tmp_path / "extracts.csv"))


def test_an_extract_outside_the_snapshot_fails(corpus, tmp_path):
    with pytest.raises(ValueError, match=re.escape("description: b-latest.osm.pbf")):
        extracts.table(corpus, _index(tmp_path / "extracts.csv", names=("a",)))


def test_write_gives_a_csv_that_reads_back(corpus, tmp_path):
    out = tmp_path / "out" / "extracts.csv"
    table = extracts.write(corpus, _index(tmp_path / "extracts.csv"), out)
    assert pl.read_csv(out, schema=extracts.SCHEMA).equals(table)


def test_an_extract_recorded_twice_fails(corpus, tmp_path):
    entries = json.loads((corpus / extracts.WEBSITE).read_text())
    (corpus / extracts.WEBSITE).write_text(json.dumps([*entries, entries[0]]))
    with pytest.raises(ValueError, match=re.escape("website: a-latest.osm.pbf:")):
        extracts.table(corpus, _index(tmp_path / "extracts.csv"))
