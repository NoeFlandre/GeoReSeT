"""``texts/``: the text the Corpus fetched, one table per source and kind of text.

The polygons of the Corpus come back from the Geofabrik extracts (``pampa-corpus extract``), but their text
was fetched once: website pages, Wikipedia and Wikivoyage articles at pinned revisions, Wikidata facts, and
the language and sentences the models gave each OSM ``description``. ``texts/`` keeps that text, and the links
from a Wikipedia or Wikivoyage article to its polygons, which the build reads (``pampa_corpus.rebuild``).

v5.0 moved these tables out of ``sources/`` as they were, with what only the build needed (the ``extracts``
each row was stored in), the sentence tables and the first LFM2.5 labels. ``tidy`` (v5.1) leaves those out:

* the sentences are slices of the sections (``text[start_char:end_char]``) and ``data/`` holds them;
* the first labels are replaced by ``labels/lfm25``;
* a column that copies another (``extract`` of a Wikipedia article is its ``full_text``) or is always empty;
* a second row of a key, fetched apart by two extracts: the row ``Table.best`` ranks first stays.

``check`` proves the rest is kept: every key, and every kept row as it was. The removed tables, columns and
rows stay at the v5.0 and v4.0.2 tags.

    pampa-corpus texts-tidy --ref v5.0 --work /tmp/texts
"""

import json
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl
from pampa_common.log import say

from pampa_corpus import hub
from pampa_corpus.build.release import REPO

FOLDER = "texts"
REGIONS = "extracts"  # v5.0's column: the Geofabrik extracts a row was stored in
ROW_GROUP = 10_000  # rows per row group, so that a reader can take part of a file
LAST = 2**32  # a rank past every row's


@dataclass(frozen=True)
class Table:
    """A table of ``texts/``: its path, its path at v5.0, its key, what it leaves out, which row it keeps."""

    path: str
    old: str
    key: tuple[str, ...]
    about: str  # one line for the README
    copies: Mapping[str, str] = field(default_factory=dict)  # column left out -> the column it equals
    empty: tuple[str, ...] = ()  # columns left out because no row has a value
    best: tuple[pl.Expr, ...] = ()  # sort keys, ascending: of the rows of one key, the first is kept

    @property
    def dropped(self) -> tuple[str, ...]:
        """Every column of the v5.0 table that this table leaves out."""
        return (REGIONS, *self.copies, *self.empty)


def _first(column: str, value: str) -> pl.Expr:
    """Sorts the rows whose ``column`` is ``value`` first."""
    return pl.col(column).ne_missing(value)


def _longest(column: str) -> pl.Expr:
    """Sorts the rows with the longest ``column`` first."""
    return -pl.col(column).str.len_chars().fill_null(0).cast(pl.Int64)


def _newest(column: str) -> pl.Expr:
    """Sorts the rows with the latest ``column`` (an ISO 8601 time) first, a missing one last."""
    return pl.col(column).rank("dense", descending=True).fill_null(LAST)


TABLES = (
    Table(
        "website/pages",
        "website/pages",
        ("url", "field"),
        "One web page per URL and OSM tag (`website`, `contact:website`): what Trafilatura read, its GlotLID "
        "language and its SaT sentences.",
        best=(_first("text_status", "success"), _longest("text")),
    ),
    *(
        table
        for project, empty in [("wikipedia", ("categories",)), ("wikivoyage", ("article_id", "fetch_error"))]
        for table in (
            Table(
                f"{project}/documents",
                f"{project}/documents",
                ("document_id",),
                f"One {project.title()} article at a pinned revision, as plain text, with its Wikidata item "
                "and licence.",
                copies={"extract": "full_text"} if project == "wikipedia" else {},
                empty=empty,
                best=(_first("fetch_status", "ok"), _newest("retrieved_at"), _longest("full_text")),
            ),
            Table(
                f"{project}/sections",
                f"{project}/sections",
                ("section_id",),
                f"One section of a {project.title()} article, read from the rendered page. SaT split each "
                "section into the sentences of `data/`.",
                best=(_longest("text"),),
            ),
        )
    ),
    Table(
        "wikidata/facts",
        "wikidata/facts",
        ("fact_id",),
        "One Wikidata statement about an item an article is about, with its qualifiers and references.",
        best=(_newest("retrieved_at"),),
    ),
    Table(
        "osm/descriptions",
        "osm_description/tags",
        ("description_identity",),
        "One OSM `description` tag value, its Lingua language and its SaT sentences.",
    ),
    Table(
        "osm/wiki_links",
        "wiki/links",
        ("polygon_id", "document_id"),
        "One link from a Wikipedia or Wikivoyage article to an OSM polygon, as the article's fetch "
        "resolved it.",
    ),
)

# The v5.0 tables left out whole: the sentences (slices of the sections) and the first LFM2.5 labels.
REMOVED = (
    "wikipedia/sentences",
    "wikivoyage/sentences",
    "website/labels",
    "wikipedia/labels",
    "wikivoyage/labels",
    "osm_description/labels",
)


@dataclass
class Report:
    """What ``tidy`` read and wrote for one table, and what ``check`` found."""

    table: str
    old: str
    rows_in: int = 0
    rows_out: int = 0
    duplicates: int = 0  # rows left out because another row of their key was kept
    differing: int = 0  # of those, rows whose kept columns differ from the kept row's
    dropped: list[str] = field(default_factory=list)
    lost_keys: int = 0  # keys of the input with no row out: must be 0
    changed: int = 0  # rows out that are not a row of the input, on the kept columns: must be 0
    repeated: int = 0  # keys with more than one row out: must be 0

    @property
    def ok(self) -> bool:
        """Whether every key kept one row, as it was."""
        return self.lost_keys == 0 and self.changed == 0 and self.repeated == 0


def kept(table: Table, columns: list[str]) -> list[str]:
    """The columns of a v5.0 file of ``table`` that it keeps."""
    return [c for c in columns if c not in table.dropped]


def unused(table: Table, frame: pl.DataFrame) -> list[str]:
    """The columns ``table`` leaves out that hold something no kept column holds: must be none."""
    return sorted([*_filled(table, frame), *_differ(table, frame)])


def _filled(table: Table, frame: pl.DataFrame) -> list[str]:
    """The columns ``table`` leaves out as empty that hold a value (an empty string or JSON array is none)."""
    present = [c for c in table.empty if c in frame.columns]
    return [c for c in present if frame[c].drop_nulls().cast(pl.String).is_in(["", "[]"]).not_().any()]


def _differ(table: Table, frame: pl.DataFrame) -> list[str]:
    """The columns ``table`` leaves out as copies that differ from the column they copy."""
    present = {c: of for c, of in table.copies.items() if c in frame.columns}
    return [c for c, of in present.items() if not frame[c].eq_missing(frame[of]).all()]


def hashes(frame: pl.DataFrame) -> pl.DataFrame:
    """Two independent 64-bit hashes of each row."""
    # pragma: no mutate start (any two different seeds)
    return pl.DataFrame({"h1": frame.hash_rows(seed=0), "h2": frame.hash_rows(seed=0x5EED)})
    # pragma: no mutate end


def tidy(table: Table, frame: pl.DataFrame) -> pl.DataFrame:
    """One row per key of ``frame`` (a v5.0 file of ``table``), without the columns it leaves out.

    Raises if a column left out holds something no kept column holds.
    """
    left = unused(table, frame)
    if left:
        raise ValueError(f"{table.path}: columns left out still hold values: {left}")
    columns = kept(table, frame.columns)
    order = [f"_best{i}" for i in range(len(table.best))]
    ranked = (
        frame.select(columns)
        .with_row_index("_row")
        .with_columns(rank.alias(name) for rank, name in zip(table.best, order, strict=True))
    )
    first = ranked.sort([*order, "_row"]).unique(list(table.key), keep="first", maintain_order=True)
    return first.sort("_row").select(columns)


def check(table: Table, frame: pl.DataFrame, out: pl.DataFrame) -> Report:
    """Compare a v5.0 file of ``table`` with what ``tidy`` made of it."""
    columns = kept(table, frame.columns)
    key = list(table.key)
    before, after = hashes(frame.select(columns)), hashes(out.select(columns))
    report = Report(table.path, table.old, frame.height, out.height, frame.height - out.height)
    report.differing = before.join(after, on=["h1", "h2"], how="anti").height
    report.dropped = [c for c in table.dropped if c in frame.columns]
    report.lost_keys = (
        frame.select(key).unique().join(out.select(key), on=key, how="anti", nulls_equal=True).height
    )
    report.changed = after.join(before, on=["h1", "h2"], how="anti").height
    report.repeated = int(out.select(key).is_duplicated().sum())
    return report


def tidy_file(table: Table, source: Path, target: Path) -> Report:
    """Tidy one v5.0 file into ``target`` and check it; nothing is written if the check fails."""
    frame = pl.read_parquet(source)
    out = tidy(table, frame)
    report = check(table, frame, out)
    if report.ok:
        target.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(target, compression="zstd", row_group_size=ROW_GROUP)  # pragma: no mutate
    return report


def tidy_all(old: Path, new: Path) -> list[Report]:
    """Tidy every table of ``old`` (a copy of v5.0's ``texts/``) into ``new``: per table, one report.

    Each v5.0 file holds every row of its keys (the v5.0 repack sharded them by key), so files are tidied
    apart and keep their names.
    """
    reports = []
    for table in TABLES:
        files = sorted((old / table.old).glob("train-*.parquet"))
        if not files:
            raise ValueError(f"no file in {old / table.old}")
        parts = [tidy_file(table, f, new / table.path / f.name) for f in files]
        reports.append(merge(table, parts))
    return reports


COUNTS = ("rows_in", "rows_out", "duplicates", "differing", "lost_keys", "changed", "repeated")


def merge(table: Table, parts: list[Report]) -> Report:
    """One report for a table from the reports of its files."""
    counts = {name: sum(getattr(p, name) for p in parts) for name in COUNTS}
    return Report(table.path, table.old, dropped=sorted({c for p in parts for c in p.dropped}), **counts)


def readme(reports: list[Report]) -> str:
    """The README of ``texts/``: each table, its key, its rows, and what v5.1 left out."""
    rows = {r.table: r for r in reports}
    lines = [
        "# texts",
        "",
        "The text the Corpus fetched once. The Geofabrik extracts give back the polygons, but not this text.",
        "Each folder is one source. Each table has one row per key.",
        "",
        "| Table | Key | Rows | What a row is |",
        "| --- | --- | --- | --- |",
        *(
            f"| `{t.path}` | {', '.join(f'`{k}`' for k in t.key)} | {rows[t.path].rows_out:,} | {t.about} |"
            for t in TABLES
        ),
        "",
        "A sentence of `data/` comes from a section, a web page or a description. Join `osm/wiki_links` on",
        "`document_id` to find the polygons of an article.",
        "",
        "Up to v5.0 this folder also held the sentence tables and the first LFM2.5 labels. The sentences are",
        "in `data/`, and `labels/lfm25` replaces the first labels. Get them, and every row left out here, at",
        "the v5.0 tag.",
        "",
        "Wikidata facts are under CC0 1.0. The rest has the terms of its source, given on each row.",
        "",
    ]
    return "\n".join(lines)


def staged(new: Path) -> dict[str, Path]:
    """Path in the repo -> local file: every file of ``new`` under ``texts/``."""
    return {f"{FOLDER}/{p.relative_to(new)}": p for p in sorted(new.rglob("*")) if p.is_file()}


def replaced(files: list[str], adds: Mapping[str, Path]) -> list[str]:
    """The files of ``texts/`` that ``adds`` does not write again: the pull request deletes them."""
    return sorted(f for f in files if f.startswith(f"{FOLDER}/") and f not in adds)


def record(path: Path, revision: str, reports: list[Report]) -> Path:
    """Write the counts of every table to ``path``; raise, naming them, if a table lost or changed rows."""
    tables = [asdict(r) for r in reports]
    path.write_text(json.dumps({"revision": revision, "removed": REMOVED, "tables": tables}, indent=2) + "\n")
    failed = [r.table for r in reports if not r.ok]
    if failed:
        raise SystemExit(f"nothing opened: {failed} lost or changed rows; see {path}")
    return path


# --- Grid'5000 job: the Hub I/O around the functions above ----------------------------------------------


def publish(ref: str, work: Path) -> str:  # pragma: no cover
    """Tidy ``texts/`` of the Corpus at ``ref`` and open one pull request that replaces it; its URL.

    Nothing is opened unless every table keeps each key once, as it was.
    """
    revision = hub.revision_of(REPO, ref)
    files = sorted(hub.list_files(REPO, revision))
    local = hub.snapshot(REPO, revision, work / "old", [f"{FOLDER}/{t.old}/*" for t in TABLES])
    new = work / "new"
    reports = tidy_all(local / FOLDER, new)
    shutil.rmtree(work / "old")
    done = record(work / "tidy.json", revision, reports)
    (new / "README.md").write_text(readme(reports))
    adds = staged(new)
    say(done.read_text())
    pr = hub.open_pull_request(REPO, "v5.1: texts/ tidied, one folder per source")
    hub.commit_to_pr(REPO, pr, hub.operations(adds, replaced(files, adds)), f"texts/: tidied from {ref}")
    return f"https://huggingface.co/datasets/{REPO}/discussions/{pr}"
