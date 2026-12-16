import json
from pathlib import Path

import polars as pl
import pytest

from pampa_corpus import texts

TABLES = {t.path: t for t in texts.TABLES}
PAGES = TABLES["website/pages"]
DOCS = TABLES["wikipedia/documents"]
VOYAGE = TABLES["wikivoyage/documents"]
FACTS = TABLES["wikidata/facts"]
SECTIONS = TABLES["wikipedia/sections"]


def _pages() -> pl.DataFrame:
    """A page fetched twice (failed, then read), one fetched once, both as v5.0 stores them."""
    return pl.DataFrame(
        {
            "field": ["website", "website", "website"],
            "url": ["a.org", "a.org", "b.org"],
            "text": [None, "Hello", "Park"],
            "text_status": ["fetch_error", "success", "success"],
            "sentences": [None, ["Hello"], ["Park"]],
            "extracts": [["italy-latest"], ["centro-latest"], ["italy-latest", "centro-latest"]],
        }
    )


def _docs(extract: list[str | None] | None = None) -> pl.DataFrame:
    full = ["Roma is a city.", "Old text.", "New text."]
    return pl.DataFrame(
        {
            "document_id": ["r", "m", "m"],
            "full_text": full,
            "extract": full if extract is None else extract,
            "categories": ["[]", None, ""],
            "fetch_status": ["ok", "ok", "ok"],
            "retrieved_at": ["2025-01-01T00:00:00Z", "2025-01-01T00:00:00Z", "2025-03-01T00:00:00Z"],
            "extracts": [["italy-latest"]] * 3,
        }
    )


# --- the layout ---------------------------------------------------------------------------------------------


def test_every_table_is_one_source_folder_and_one_kind():
    assert [t.path for t in texts.TABLES] == [
        "website/pages",
        "wikipedia/documents",
        "wikipedia/sections",
        "wikivoyage/documents",
        "wikivoyage/sections",
        "wikidata/facts",
        "osm/descriptions",
        "osm/wiki_links",
    ]
    assert TABLES["osm/descriptions"].old == "osm_description/tags"
    assert TABLES["osm/wiki_links"].old == "wiki/links"


def test_no_kept_table_is_a_removed_one():
    assert not {t.old for t in texts.TABLES} & set(texts.REMOVED)
    assert all(name.endswith(("/sentences", "/labels")) for name in texts.REMOVED)


def test_every_table_leaves_out_the_extracts_column():
    assert all(texts.REGIONS in t.dropped for t in texts.TABLES)
    assert DOCS.dropped == ("extracts", "extract", "categories")
    assert VOYAGE.dropped == ("extracts", "article_id", "fetch_error")


# --- tidy ---------------------------------------------------------------------------------------------------


def test_tidy_keeps_one_row_per_key_and_prefers_the_page_that_was_read():
    out = texts.tidy(PAGES, _pages())
    assert out.columns == ["field", "url", "text", "text_status", "sentences"]
    assert out.rows() == [
        ("website", "a.org", "Hello", "success", ["Hello"]),
        ("website", "b.org", "Park", "success", ["Park"]),
    ]


def test_tidy_prefers_the_longest_page_among_pages_that_were_read():
    frame = _pages().with_columns(
        text=pl.Series(["Hi", "Hello there", "Park"]), text_status=pl.lit("success")
    )
    assert texts.tidy(PAGES, frame)["text"].to_list() == ["Hello there", "Park"]


def test_tidy_keeps_the_newest_fetch_of_an_article_and_drops_the_copy_and_empty_columns():
    out = texts.tidy(DOCS, _docs())
    assert out.columns == ["document_id", "full_text", "fetch_status", "retrieved_at"]
    assert out["full_text"].to_list() == ["Roma is a city.", "New text."]


def test_tidy_keeps_the_newest_fact_and_a_missing_time_last():
    frame = pl.DataFrame(
        {
            "fact_id": ["f", "f", "f"],
            "value": ["a", "b", "c"],
            "retrieved_at": [None, "2025-03-01", "2025-01-01"],
        }
    )
    assert texts.tidy(FACTS, frame)["value"].to_list() == ["b"]


def test_tidy_keeps_the_longest_section_and_the_file_order():
    frame = pl.DataFrame({"section_id": ["z", "s", "s"], "text": ["Z", "[ edit ] Text", "Text"]})
    assert texts.tidy(SECTIONS, frame).rows() == [("z", "Z"), ("s", "[ edit ] Text")]


def test_tidy_refuses_to_drop_a_copy_that_differs():
    with pytest.raises(ValueError, match=r"\['extract'\]"):
        texts.tidy(DOCS, _docs(extract=["Roma is a city.", "Other.", "New text."]))


def test_tidy_refuses_to_drop_an_empty_column_that_holds_a_value():
    frame = _docs().with_columns(categories=pl.Series(["[]", '["Parks"]', None]))
    with pytest.raises(ValueError, match="categories"):
        texts.tidy(DOCS, frame)


def test_unused_is_empty_when_a_left_out_column_is_missing():
    assert texts.unused(DOCS, _docs().drop("extract", "categories")) == []


# --- check --------------------------------------------------------------------------------------------------


def test_check_counts_the_rows_left_out_and_finds_nothing_lost():
    frame = _pages()
    report = texts.check(PAGES, frame, texts.tidy(PAGES, frame))
    assert report.ok
    assert (report.rows_in, report.rows_out, report.duplicates, report.differing) == (3, 2, 1, 1)
    assert (report.table, report.old, report.dropped) == ("website/pages", "website/pages", ["extracts"])


def test_check_counts_a_duplicate_equal_to_the_kept_row_as_not_differing():
    frame = _pages().with_columns(
        text=pl.lit("Hello"), text_status=pl.lit("success"), sentences=pl.lit(["Hello"])
    )
    frame = frame.with_columns(url=pl.Series(["a.org", "a.org", "b.org"]))
    report = texts.check(PAGES, frame, texts.tidy(PAGES, frame))
    assert (report.duplicates, report.differing) == (1, 0)


def test_check_finds_a_lost_key_a_changed_row_and_a_repeated_key():
    frame = _pages()
    out = frame.drop("extracts")
    assert texts.check(PAGES, frame, out.head(1)).lost_keys == 1
    assert texts.check(PAGES, frame, out.with_columns(text=pl.lit("x"))).changed == 3
    assert texts.check(PAGES, frame, out).repeated == 2
    assert not texts.check(PAGES, frame, out).ok


# --- files --------------------------------------------------------------------------------------------------


def _write(path: Path, frame: pl.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def _v5(root: Path) -> Path:
    """A v5.0 texts/ with one file per kept table, the pages in two shards."""
    old = root / "old"
    pages = _pages()
    _write(old / "website/pages/train-00000-of-00002.parquet", pages.head(2))
    _write(old / "website/pages/train-00001-of-00002.parquet", pages.tail(1))
    ranked = {"text": ["T"], "full_text": ["T"], "fetch_status": ["ok"], "retrieved_at": ["2025-01-01"]}
    for table in texts.TABLES[1:]:
        columns = {} if table.path.startswith("osm/") else ranked
        frame = pl.DataFrame({**{k: ["k"] for k in table.key}, **columns, "extracts": [["italy-latest"]]})
        _write(old / table.old / "train-00000-of-00001.parquet", frame)
    return old


def test_tidy_all_writes_each_file_under_its_new_path_with_its_name(tmp_path):
    reports = texts.tidy_all(_v5(tmp_path), tmp_path / "new")
    assert all(r.ok for r in reports)
    assert sorted(
        str(p.relative_to(tmp_path / "new")) for p in (tmp_path / "new").rglob("*.parquet")
    ) == sorted(
        [
            "website/pages/train-00000-of-00002.parquet",
            "website/pages/train-00001-of-00002.parquet",
            *(f"{t.path}/train-00000-of-00001.parquet" for t in texts.TABLES[1:]),
        ]
    )
    pages = reports[0]
    assert (pages.rows_in, pages.rows_out, pages.duplicates) == (3, 2, 1)
    assert pl.read_parquet(tmp_path / "new/osm/descriptions/*.parquet").columns == ["description_identity"]


def test_tidy_all_needs_every_table(tmp_path):
    old = _v5(tmp_path)
    for path in (old / "wikidata").rglob("*.parquet"):
        path.unlink()
    with pytest.raises(ValueError, match="wikidata/facts"):
        texts.tidy_all(old, tmp_path / "new")


def test_tidy_file_writes_nothing_when_the_check_fails(tmp_path, monkeypatch):
    source = _write(tmp_path / "in.parquet", _pages())
    monkeypatch.setattr(texts, "tidy", lambda table, frame: frame.drop("extracts").head(1))
    report = texts.tidy_file(PAGES, source, tmp_path / "out.parquet")
    assert not report.ok
    assert not (tmp_path / "out.parquet").exists()


def test_merge_adds_the_counts_of_every_file():
    parts = [
        texts.Report("t", "o", 3, 2, 1, 1, ["extracts"]),
        texts.Report("t", "o", 4, 4, lost_keys=1, dropped=["x"]),
    ]
    total = texts.merge(PAGES, parts)
    assert (total.rows_in, total.rows_out, total.duplicates, total.differing, total.lost_keys) == (
        7,
        6,
        1,
        1,
        1,
    )
    assert (total.table, total.old, total.dropped) == ("website/pages", "website/pages", ["extracts", "x"])


def test_the_readme_lists_every_table_with_its_rows_and_no_semicolon(tmp_path):
    reports = texts.tidy_all(_v5(tmp_path), tmp_path / "new")
    text = texts.readme(reports)
    assert text == (Path(__file__).parent / "data/texts_readme_snapshot.md").read_text()
    assert ";" not in text


def test_staged_puts_every_new_file_under_texts(tmp_path):
    _write(tmp_path / "new/osm/descriptions/train-00000-of-00001.parquet", pl.DataFrame({"a": [1]}))
    (tmp_path / "new/README.md").write_text("# texts\n")
    adds = texts.staged(tmp_path / "new")
    assert sorted(adds) == [
        "texts/README.md",
        "texts/osm/descriptions/train-00000-of-00001.parquet",
    ]


def test_replaced_deletes_the_old_texts_files_only():
    files = ["texts/wiki/links/a.parquet", "texts/website/pages/p.parquet", "data/x.parquet"]
    adds = {"texts/website/pages/p.parquet": Path("p")}
    assert texts.replaced(files, adds) == ["texts/wiki/links/a.parquet"]


def test_record_writes_the_counts_and_stops_when_a_table_lost_rows(tmp_path):
    good = texts.Report("website/pages", "website/pages", 3, 2, 1, 1, ["extracts"])
    path = texts.record(tmp_path / "tidy.json", "abc", [good])
    saved = json.loads(path.read_text())
    assert saved["revision"] == "abc"
    assert saved["removed"] == list(texts.REMOVED)
    assert saved["tables"][0]["duplicates"] == 1
    with pytest.raises(SystemExit, match="osm/wiki_links"):
        texts.record(
            tmp_path / "tidy.json", "abc", [good, texts.Report("osm/wiki_links", "wiki/links", lost_keys=1)]
        )
