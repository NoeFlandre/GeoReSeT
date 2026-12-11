import json
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from georeset import cli, hub, texts

runner = CliRunner()
DOCS = texts.Table("docs", "wiki/docs", ("document_id",))


def _write(path: Path, frame: pl.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def _docs(tmp_path: Path) -> list[Path]:
    """Two overlapping extracts: one article in both, one fetched apart, one twice in an extract."""
    return [
        _write(
            tmp_path / "in" / "italy-latest.parquet",
            pl.DataFrame(
                {"document_id": ["a", "b", "c", "c"], "text": ["A", "B", "C", "C"], "n": [1, 2, 3, 3]},
                schema={"document_id": pl.String, "text": pl.String, "n": pl.Int32},
            ),
        ),
        _write(
            tmp_path / "in" / "centro-latest.parquet",
            pl.DataFrame(
                {"document_id": ["a", "b"], "text": ["A", "B, again"], "n": [1, 2], "extra": ["x", None]}
            ),
        ),
    ]


def _rows(out: Path, name: str = "docs") -> pl.DataFrame:
    return pl.read_parquet(out / name / "*.parquet").sort("document_id", "text")


# --- repack -----------------------------------------------------------------------------------------------


def test_repack_stores_each_row_once_and_checks_nothing_was_lost(tmp_path):
    manifest = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out", "rev")
    assert manifest.ok
    assert (manifest.files, manifest.rows_in, manifest.rows_out, manifest.mismatches, manifest.lost) == (
        2,
        6,
        5,
        0,
        0,
    )


def test_repack_keeps_rows_that_differ_and_counts_rows_held_twice(tmp_path):
    texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out", "rev")
    rows = {
        (r["document_id"], r["text"], r["extra"]): r["extracts"] for r in _rows(tmp_path / "out").to_dicts()
    }
    assert rows == {
        ("a", "A", None): ["italy-latest"],
        ("a", "A", "x"): ["centro-latest"],
        ("b", "B", None): ["italy-latest"],
        ("b", "B, again", None): ["centro-latest"],
        ("c", "C", None): ["italy-latest", "italy-latest"],
    }


def test_the_manifest_records_lacking_columns_widened_types_and_the_schema(tmp_path):
    manifest = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out", "rev")
    assert manifest.lacking == {"extra": ["italy-latest"]}
    assert manifest.widened == {"n": {"Int32": ["italy-latest"]}}
    assert manifest.schema == {"document_id": "String", "text": "String", "n": "Int64", "extra": "String"}
    assert (manifest.revision, manifest.folder, manifest.shards) == ("rev", "wiki/docs", 1)
    manifest.write(tmp_path / "m" / "docs.json")
    assert json.loads((tmp_path / "m" / "docs.json").read_text())["rows_out"] == 5


def test_every_shard_is_written_even_empty_and_a_key_stays_in_one_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(texts, "SHARD_BYTES", 1)  # as many shards as upstream bytes
    manifest = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out", "rev")
    shards = sorted((tmp_path / "out" / "docs").glob("*.parquet"))
    assert manifest.ok
    assert len(shards) == manifest.shards > 3
    assert shards[0].name == f"train-00000-of-{manifest.shards:05d}.parquet"
    homes = pl.concat(pl.read_parquet(s).with_columns(shard=pl.lit(s.name)) for s in shards)
    assert homes.group_by("document_id").agg(pl.col("shard").n_unique())["shard"].to_list() == [1, 1, 1]
    assert homes.height == 5


def test_a_shard_is_sorted_by_key(tmp_path):
    texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out", "rev")
    ids = pl.read_parquet(tmp_path / "out" / "docs" / "*.parquet")["document_id"].to_list()
    assert ids == sorted(ids)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda f: f.slice(1),  # a row lost
        lambda f: pl.concat([f, f.head(1)]),  # a row added
        lambda f: f.with_columns(pl.col("text").str.to_uppercase()),  # a value changed
        lambda f: f.with_columns(pl.col("extracts").list.slice(0, 1)),  # an extract's copy lost
    ],
)
def test_the_check_finds_any_change_to_the_written_shards(tmp_path, tamper):
    files = _docs(tmp_path)
    done = texts.split(DOCS, files, tmp_path / "work", "rev")
    texts.write_shards(DOCS, done, tmp_path / "work", tmp_path / "out")
    shard = next((tmp_path / "out" / "docs").glob("*.parquet"))
    assert texts.mismatches(done.upstream, texts.written(DOCS, tmp_path / "out")).is_empty()
    tamper(pl.read_parquet(shard)).write_parquet(shard)
    assert not texts.mismatches(done.upstream, texts.written(DOCS, tmp_path / "out")).is_empty()


def test_a_table_with_no_upstream_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no upstream file for docs"):
        texts.repack(DOCS, [], tmp_path / "work", tmp_path / "out")
    assert texts.written(DOCS, tmp_path / "missing").is_empty()


def test_two_different_rows_are_never_merged_by_a_hash():
    frame = pl.DataFrame({"k": ["a", "a"], "v": ["x", "y"], texts.REGION: ["r", "r"]})
    assert sorted(texts.pack(frame, ("k",))["v"].to_list()) == ["x", "y"]


# --- website: pages, not polygons -------------------------------------------------------------------------


def _polygons(**overrides) -> pl.DataFrame:
    row = {"polygon_id": "way/1", "geometry": "POLYGON(...)"}
    for name in texts.WEBSITE_FIELDS:
        row[name] = None
        for column in texts.WEBSITE_COLUMNS:
            row[f"{name}_{column}"] = None
        row[f"{name}_text_status"] = row[f"{name}_sentence_status"] = "absent"
    row |= {"website": "https://a.org", "website_text": "Hi", "website_text_status": "success"}
    row |= {"website_sentence_status": "success"}
    frame = pl.DataFrame([row | overrides])
    return frame.with_columns(
        website_sentences=pl.Series([["Hi"]]),
        contact_website_sentences=pl.Series([None], dtype=pl.List(pl.String)),
    )


def test_website_pages_are_the_fields_with_a_url():
    pages = texts.website_pages(_polygons(contact_website="https://b.org").lazy()).collect()
    assert pages.select("field", "url", "text", "text_status").to_dicts() == [
        {"field": "website", "url": "https://a.org", "text": "Hi", "text_status": "success"},
        {"field": "contact_website", "url": "https://b.org", "text": None, "text_status": "absent"},
    ]
    assert pages.columns == ["field", "url", *texts.WEBSITE_COLUMNS]


@pytest.mark.parametrize(
    ("overrides", "lost"),
    [
        ({}, 0),
        ({"contact_website_text_status": "fetch_error"}, 1),  # a status, but no URL
        ({"contact_website_sentence_status": None}, 1),
        ({"contact_website_text": "orphan"}, 1),
        ({"website": None}, 1),  # the website field's text would be dropped with its URL
    ],
)
def test_unfetched_finds_what_website_pages_would_drop(overrides, lost):
    assert texts.unfetched(_polygons(**overrides).lazy()).collect().height == lost


def test_the_website_table_counts_what_it_would_lose(tmp_path):
    files = [_write(tmp_path / "in" / "x-latest.parquet", _polygons(contact_website_text="orphan"))]
    manifest = texts.repack(texts.TABLES["website/pages"], files, tmp_path / "work", tmp_path / "out")
    assert (manifest.lost, manifest.mismatches, manifest.ok) == (1, 0, False)


# --- every file of sources/ accounted for ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("sources/wiki/wikipedia/sentences/italy-latest.parquet", texts.TEXTS),
        ("sources/wiki/labels/wikipedia/sentences/italy-latest.parquet", texts.TEXTS),
        ("sources/website/polygons/italy-latest.parquet", texts.TEXTS),
        ("sources/website/rejections/italy-latest.parquet", texts.EXTRACTS),
        ("sources/wiki/polygons/italy-latest.parquet", texts.EXTRACTS),
        ("sources/description/data/italy-latest.parquet", texts.EXTRACTS),
        (
            "sources/wiki/language_splits/wikipedia_documents_by_language/lang-it/part-00000-of-00001.parquet",
            texts.DERIVED,
        ),
        ("sources/website/analysis_observations/italy-latest.parquet", texts.PROVENANCE),
        ("sources/description/language-v1/README.md", texts.PROVENANCE),
        ("sources/extracts.csv", texts.PROVENANCE),
    ],
)
def test_every_file_of_sources_has_a_fate(path, kind):
    assert texts.fate(path) == kind


def test_a_file_outside_sources_has_no_fate():
    with pytest.raises(ValueError, match="not a file of sources/"):
        texts.fate("data/website/x.parquet")


def test_the_inventory_sums_files_and_bytes_per_fate(tmp_path):
    listing = tmp_path / "files.csv"
    pl.DataFrame(
        {
            "path": [
                "sources/wiki/wikipedia/documents/a.parquet",
                "sources/wiki/README.md",
                "sources/x.json",
            ],
            "size": [10, 1, 2],
        }
    ).write_csv(listing)
    result = runner.invoke(cli.app, ["texts-inventory", str(listing)])
    assert result.exit_code == 0, result.output
    assert texts.inventory(pl.read_csv(listing)).rows() == [("provenance", 2, 3), ("texts", 1, 10)]


# --- command line ------------------------------------------------------------------------------------------


def test_texts_open_prints_the_staging_pull_request(monkeypatch):
    monkeypatch.setattr(hub, "open_pull_request", lambda repo, title: {cli.REPO: 42}[repo])
    result = runner.invoke(cli.app, ["texts-open"])
    assert result.exit_code == 0
    assert result.output == "42\n"


def test_texts_repack_publishes_one_table(monkeypatch):
    calls = []
    manifest = texts.Manifest("docs", "wiki/docs", "rev", 2, 6, rows_out=4)
    monkeypatch.setattr(
        texts, "publish", lambda table, ref, pr, work: calls.append((table, ref, pr, work)) or manifest
    )
    result = runner.invoke(cli.app, ["texts-repack", "--table", "wikidata/facts", "--pr", "7", "--work", "w"])
    assert result.exit_code == 0, result.output
    assert calls == [(texts.TABLES["wikidata/facts"], "v4.0.2", 7, Path("w"))]
    assert result.output == "wikidata/facts: 6 rows in, 4 out, nothing lost\n"


# --- language_splits --------------------------------------------------------------------------------------


def _split(tmp_path: Path, rows: dict[str, list[object]]) -> list[Path]:
    return [_write(tmp_path / "splits" / "lang-it" / "part-00000-of-00001.parquet", pl.DataFrame(rows))]


def test_a_partition_whose_rows_texts_holds_is_derived(tmp_path):
    texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    packed = sorted((tmp_path / "out" / "docs").glob("*.parquet"))
    files = _split(
        tmp_path, {"document_id": ["a", "b"], "text": ["A", "B, again"], "n": [1, 2], "extra": [None, None]}
    )
    result = texts.partition("wikipedia_documents_by_language", files, packed)
    assert (result.table, result.files, result.rows, result.missing, result.extra) == (
        "wikipedia/documents",
        1,
        2,
        0,
        [],
    )
    assert result.derived


def test_a_partition_with_a_row_or_a_column_texts_lacks_is_not_derived(tmp_path):
    texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    packed = sorted((tmp_path / "out" / "docs").glob("*.parquet"))
    files = _split(
        tmp_path, {"document_id": ["a", "z"], "text": ["A", "Z"], "n": [1, 9], "language": ["it", "it"]}
    )
    result = texts.partition("wikipedia_documents_by_language", files, packed)
    assert (result.rows, result.missing, result.extra) == (2, 1, ["language"])
    assert not result.derived


@pytest.mark.parametrize(("missing", "code"), [(0, 0), (3, 1)])
def test_texts_partitions_exits_1_unless_every_configuration_is_derived(monkeypatch, missing, code):
    found = [texts.Partition("wikipedia_documents_by_language", "wikipedia/documents", 4, 10, missing, [])]
    monkeypatch.setattr(texts, "check_partitions", lambda pr, ref, work: {(5, "v4.0.2"): found}[(pr, ref)])
    result = runner.invoke(cli.app, ["texts-partitions", "--pr", "5"])
    assert result.exit_code == code
    assert result.output == f"wikipedia_documents_by_language: 10 rows, {missing} missing, extra []\n"


def test_provenance_copies_keep_every_provenance_file_under_provenance_sources():
    files = [
        "sources/website/README.md",
        "sources/wiki/manifests/run.json",
        "sources/wiki/wikipedia/sentences/a.parquet",
        "sources/website/rejections/x.parquet",
    ]
    assert texts.provenance_copies(files) == {
        "provenance/sources/website/README.md": "sources/website/README.md",
        "provenance/sources/wiki/manifests/run.json": "sources/wiki/manifests/run.json",
    }


def test_the_provenance_command_copies_and_records_the_listing(tmp_path, monkeypatch):
    listing = tmp_path / "files.csv"
    listing.write_text(
        "path,size\nsources/website/README.md,3\nsources/wiki/wikipedia/sentences/a.parquet,10\n"
    )
    commits = []
    monkeypatch.setattr(
        hub, "commit_to_pr", lambda repo, pr, ops, message: commits.append((repo, pr, ops, message))
    )
    result = runner.invoke(cli.app, ["texts-provenance", "--pr", "31", str(listing)])
    assert result.exit_code == 0, result.output
    ((repo, pr, ops, message),) = commits
    assert repo == texts.REPO
    assert message.startswith("provenance/sources/")
    assert pr == 31
    assert sorted(type(op).__name__ for op in ops) == ["CommitOperationAdd", "CommitOperationCopy"]
    assert sorted(op.path_in_repo for op in ops) == [
        "provenance/sources/files.csv",
        "provenance/sources/website/README.md",
    ]
    assert "1 files" in result.output


# --- the tables, and the details the checks above rely on ---------------------------------------------------


def test_the_tables_of_texts_and_where_each_comes_from():
    assert {(t.name, t.folder, t.key) for t in texts.TABLES.values()} == {
        ("website/pages", "website/polygons", ("url", "field")),
        ("wikipedia/documents", "wiki/wikipedia/documents", ("document_id",)),
        ("wikipedia/sections", "wiki/wikipedia/sections", ("section_id",)),
        ("wikipedia/sentences", "wiki/wikipedia/sentences", ("sentence_id",)),
        ("wikivoyage/documents", "wiki/wikivoyage/documents", ("document_id",)),
        ("wikivoyage/sections", "wiki/wikivoyage/sections", ("section_id",)),
        ("wikivoyage/sentences", "wiki/wikivoyage/sentences", ("sentence_id",)),
        ("wikidata/facts", "wiki/wikidata/facts", ("fact_id",)),
        ("wiki/links", "wiki/polygon_document_links", ("polygon_id", "document_id")),
        ("osm_description/tags", "description/language-v1/data", ("description_identity",)),
        ("website/labels", "website/labels/polygons", ("label_id",)),
        ("wikipedia/labels", "wiki/labels/wikipedia/sentences", ("label_id",)),
        ("wikivoyage/labels", "wiki/labels/wikivoyage/sentences", ("label_id",)),
        ("osm_description/labels", "description/labels/language-v1/data", ("label_id",)),
    }
    assert all(name == table.name for name, table in texts.TABLES.items())


def test_hashes_and_counts_have_their_columns():
    assert texts.hashes(pl.DataFrame({"a": [1, 2]}), ["a"]).columns == ["h1", "h2"]
    assert texts.written(DOCS, Path("missing")).schema == pl.Schema(
        {"h1": pl.UInt64, "h2": pl.UInt64, "len": pl.UInt32, texts.REGION: pl.String}
    )


def test_a_mismatch_names_its_extract_hash_and_both_counts():
    upstream = pl.DataFrame({texts.REGION: ["r"], "h1": [1], "h2": [2], "len": [1]})
    found = texts.mismatches(upstream, upstream.head(0))
    assert found.columns == [texts.REGION, "h1", "h2", "upstream", "texts"]
    assert found.rows() == [("r", 1, 2, 1, 0)]


def test_a_repack_records_its_table_and_by_default_no_revision(tmp_path):
    manifest = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    assert (manifest.table, manifest.revision, manifest.rows_out) == ("docs", "", 5)
    again = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work2", tmp_path / "out")  # the folder exists
    assert again.ok


def test_rows_lost_are_counted_over_every_file(tmp_path):
    losing = texts.Table("docs", "wiki/docs", ("document_id",), dropped=lambda frame: frame.head(1))
    manifest = texts.repack(losing, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    assert manifest.lost == 2
    assert not manifest.ok


def test_rows_written_are_counted_over_every_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(texts, "SHARD_BYTES", 1)
    manifest = texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    assert manifest.rows_out == 5


def test_the_manifest_is_written_as_sorted_indented_json_in_new_folders(tmp_path):
    manifest = texts.Manifest("docs", "wiki/docs", "rev", 1, 2)
    path = tmp_path / "a" / "b" / "docs.json"
    manifest.write(path)
    manifest.write(path)  # again, over the folders it made
    expected = json.dumps(json.loads(path.read_text()), indent=2, sort_keys=True) + "\n"
    assert path.read_text() == expected
    assert path.read_text().startswith('{\n  "files": 1,')


def test_a_partition_counts_rows_and_columns_over_every_file(tmp_path):
    texts.repack(DOCS, _docs(tmp_path), tmp_path / "work", tmp_path / "out")
    packed = sorted((tmp_path / "out" / "docs").glob("*.parquet"))
    rows = {"document_id": ["a", "z"], "text": ["A", "Z"], "n": [1, 9]}
    files = [
        _write(tmp_path / "s" / "one.parquet", pl.DataFrame({**rows, "language": ["it", "it"]})),
        _write(tmp_path / "s" / "two.parquet", pl.DataFrame({**rows, "script": ["Latn", "Latn"]})),
    ]
    result = texts.partition("wikipedia_documents_by_language", files, packed)
    assert result.configuration == "wikipedia_documents_by_language"
    assert (result.rows, result.missing, result.extra) == (4, 2, ["language", "script"])
