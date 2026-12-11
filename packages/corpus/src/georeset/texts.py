"""``texts/``: the text the Corpus fetched, the one input the Geofabrik extracts cannot give back.

Every polygon of the Corpus comes from the extracts (``georeset extract``), but its text was fetched once:
website pages, Wikipedia and Wikivoyage articles at pinned revisions, Wikidata facts, and the language and
sentences models gave each OSM ``description``. Up to v4.0.2 that text sat in ``sources/``, three upstream
datasets copied file for file, one file per Geofabrik extract, so a page or an article stored in two
overlapping extracts was stored twice.

``repack`` moves each of those tables to ``texts/<table>/`` once, losslessly: one row per distinct row of
the upstream table, with ``extracts``, the extracts it was stored in (an extract twice when it held the row
twice). The same key can hold two rows, because two extracts fetched it apart: a page that failed in one
and succeeded in the other, an article whose edit links rendered differently. Both rows are kept.

``check`` proves it: for every extract, the rows of ``texts/`` that name it are, as a multiset, the rows
of its upstream file. The two sides are read apart (the upstream files, the written shards) and compared
by two 64-bit row hashes. A column an upstream file lacked reads as null, and a narrower type is widened to
the widest the files use (``Int32`` to ``Int64``); ``Manifest`` records both, per extract.

    georeset texts-repack --table wikipedia/sections --work /tmp/texts
"""

import json
import math
import shutil
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl

from georeset import hub
from georeset.build.release import REPO

REGION = "_extract"  # while repacking: the extract a row came from
REGIONS = "extracts"  # in texts/: the extracts a row was stored in
SHARD_BYTES = 400_000_000  # upstream bytes per output shard; repacking only shrinks a table
WEBSITE_FIELDS = ("website", "contact_website")
WEBSITE_COLUMNS = (  # per field, after the field's name: what the fetch and the models gave the page
    "text",
    "word_count",
    "text_status",
    "language",
    "language_probability",
    "sentences",
    "sentence_count",
    "sentence_status",
)


def _same(frame: pl.LazyFrame) -> pl.LazyFrame:
    return frame


def website_pages(polygons: pl.LazyFrame) -> pl.LazyFrame:
    """One row per (polygon, website field) with a URL: the URL and what its fetch gave.

    The rest of a polygon row is OSM data the extracts give back; a field without a URL was never fetched
    (its status is ``absent``, which ``check_absent`` makes sure of).
    """
    return pl.concat(
        polygons.filter(pl.col(name).is_not_null()).select(
            field=pl.lit(name),
            url=name,
            **{column: f"{name}_{column}" for column in WEBSITE_COLUMNS},
        )
        for name in WEBSITE_FIELDS
    )


def unfetched(polygons: pl.LazyFrame) -> pl.LazyFrame:
    """The website fields with no URL that still hold something, which ``website_pages`` would lose."""
    statuses = {"text_status", "sentence_status"}
    kept = [
        pl.col(name).is_null()
        & (
            pl.any_horizontal(pl.col(f"{name}_{status}").ne_missing("absent") for status in statuses)
            | pl.any_horizontal(
                pl.col(f"{name}_{c}").is_not_null() for c in WEBSITE_COLUMNS if c not in statuses
            )
        )
        for name in WEBSITE_FIELDS
    ]
    return polygons.filter(pl.any_horizontal(kept))


@dataclass(frozen=True)
class Table:
    """A table of ``texts/``: where its upstream files are under ``sources/``, its key, what it keeps."""

    name: str
    folder: str
    key: tuple[str, ...]
    project: Callable[[pl.LazyFrame], pl.LazyFrame] = _same
    dropped: Callable[[pl.LazyFrame], pl.LazyFrame] | None = None  # upstream rows ``project`` must not lose


TABLES = {
    table.name: table
    for table in [
        Table("website/pages", "website/polygons", ("url", "field"), website_pages, unfetched),
        *(
            Table(f"{project}/{kind}", f"wiki/{project}/{kind}", (key,))
            for project in ("wikipedia", "wikivoyage")
            for kind, key in [
                ("documents", "document_id"),
                ("sections", "section_id"),
                ("sentences", "sentence_id"),
            ]
        ),
        Table("wikidata/facts", "wiki/wikidata/facts", ("fact_id",)),
        Table("wiki/links", "wiki/polygon_document_links", ("polygon_id", "document_id")),
        Table("osm_description/tags", "description/language-v1/data", ("description_identity",)),
        # The first LFM2.5 labels of each sentence, as each upstream labelled it (round 1 before v2.0).
        Table("website/labels", "website/labels/polygons", ("label_id",)),
        Table("wikipedia/labels", "wiki/labels/wikipedia/sentences", ("label_id",)),
        Table("wikivoyage/labels", "wiki/labels/wikivoyage/sentences", ("label_id",)),
        Table("osm_description/labels", "description/labels/language-v1/data", ("label_id",)),
    ]
}


def stem(path: Path) -> str:
    """The Geofabrik extract an upstream file holds: ``italy-latest.parquet`` -> ``italy-latest``."""
    return path.name.removesuffix(".parquet")


def schema(table: Table, files: Iterable[Path]) -> pl.Schema:
    """The one schema every file of ``table`` is read as: each column's widest type over the files."""
    empty = [pl.DataFrame(schema=table.project(pl.scan_parquet(f)).collect_schema()) for f in files]
    return pl.concat(empty, how="diagonal_relaxed").schema


def read(table: Table, path: Path, columns: pl.Schema) -> pl.DataFrame:
    """One upstream file of ``table`` in ``columns``, a column it lacks as null."""
    return align(table.project(pl.scan_parquet(path)).collect(), columns)


def align(frame: pl.DataFrame, columns: pl.Schema) -> pl.DataFrame:
    """``frame`` in ``columns`` and their types: a column it lacks as null, a column they lack left out."""
    missing = [pl.lit(None).alias(name) for name in columns.names() if name not in frame.columns]
    return frame.with_columns(missing).select(columns.names()).cast(dict(columns))


def hashes(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Two independent 64-bit hashes of each row's ``columns``."""
    rows = frame.select(columns)
    # pragma: no mutate start (any two different seeds)
    return pl.DataFrame({"h1": rows.hash_rows(seed=0), "h2": rows.hash_rows(seed=0x5EED)})
    # pragma: no mutate end


def bucket(frame: pl.DataFrame, key: tuple[str, ...], buckets: int) -> pl.Series:
    """The shard of each row: a hash of its key, so every row of a key lands in one shard."""
    return (frame.select(key).hash_rows(seed=3) % buckets).alias("bucket")  # pragma: no mutate (any seed)


def shard_name(index: int, count: int) -> str:
    """The Hub viewer's shard name."""
    return f"train-{index:05d}-of-{count:05d}.parquet"


def pack(frame: pl.DataFrame, key: tuple[str, ...]) -> pl.DataFrame:
    """One row per distinct row of ``frame`` (every column but ``REGION``), with its sorted ``extracts``.

    Rows are grouped on their values, not on a hash, so two different rows are never merged.
    """
    columns = [c for c in frame.columns if c != REGION]
    packed = frame.group_by(columns).agg(pl.col(REGION).sort().alias(REGIONS))
    order = hashes(packed, columns)["h1"].alias("order")  # a fixed order among the rows of one key
    return packed.with_columns(order).sort([*key, "order"]).select(*columns, REGIONS)


@dataclass
class Manifest:
    """What ``repack`` read and wrote for one table, and what ``check`` found."""

    table: str
    folder: str  # under sources/
    revision: str  # of the Corpus the upstream files were read at
    files: int
    rows_in: int
    rows_out: int = 0
    shards: int = 0
    schema: dict[str, str] = field(default_factory=dict)
    lacking: dict[str, list[str]] = field(default_factory=dict)  # column -> extracts whose file lacked it
    widened: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # column -> own type -> extracts
    lost: int = 0  # upstream rows that ``Table.dropped`` finds: must be 0
    mismatches: int = -1  # (extract, row) counts that differ between sources/ and texts/; 0 once checked

    @property
    def ok(self) -> bool:
        """Whether nothing was lost: every row checked, none dropped."""
        return self.mismatches == 0 and self.lost == 0

    def write(self, path: Path) -> None:
        """Write the manifest as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")


@dataclass(frozen=True)
class Split:
    """What ``split`` leaves: the manifest so far, the schema, and the upstream rows per (extract, hash)."""

    manifest: Manifest
    columns: pl.Schema
    upstream: pl.DataFrame


def _note_schema(manifest: Manifest, own: pl.Schema, columns: pl.Schema, region: str) -> None:
    """Record in ``manifest`` the columns one upstream file lacked or held in a narrower type."""
    for name, dtype in columns.items():
        if name not in own:
            manifest.lacking.setdefault(name, []).append(region)
        elif own[name] != dtype:
            manifest.widened.setdefault(name, {}).setdefault(str(own[name]), []).append(region)


def _spread(frame: pl.DataFrame, table: Table, region: str, buckets: int, work: Path) -> None:
    """Write one upstream file's rows into the folders of the shards their keys belong to."""
    tagged = frame.with_columns(pl.lit(region).alias(REGION), bucket(frame, table.key, buckets))
    for (index,), part in tagged.partition_by("bucket", as_dict=True).items():
        out = work / "split" / table.name / f"{index:05d}" / f"{region}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        part.drop("bucket").write_parquet(out)


def _lost(table: Table, path: Path) -> int:
    """The rows of one upstream file that ``table`` would drop and must not."""
    if table.dropped is None:
        return 0
    return table.dropped(pl.scan_parquet(path)).collect().height


def split(table: Table, files: list[Path], work: Path, revision: str) -> Split:
    """Spread the rows of every upstream file over the shards' folders; also count their row hashes."""
    if not files:
        raise ValueError(f"no upstream file for {table.name} (sources/{table.folder})")
    columns = schema(table, files)
    # pragma: no mutate start (a wrong count makes too many shards: the tests time out rather than fail)
    buckets = max(1, math.ceil(sum(f.stat().st_size for f in files) / SHARD_BYTES))
    # pragma: no mutate end
    manifest = Manifest(table.name, table.folder, revision, len(files), 0, shards=buckets)
    manifest.schema = {name: str(dtype) for name, dtype in columns.items()}
    counts = []
    for path in sorted(files):
        region = stem(path)
        manifest.lost += _lost(table, path)
        _note_schema(manifest, table.project(pl.scan_parquet(path)).collect_schema(), columns, region)
        frame = read(table, path, columns)
        manifest.rows_in += frame.height
        hashed = hashes(frame, columns.names()).group_by("h1", "h2").len()
        counts.append(hashed.with_columns(pl.lit(region).alias(REGION)))
        _spread(frame, table, region, buckets, work)
    return Split(manifest, columns, pl.concat(counts))


def _counts() -> pl.DataFrame:
    return pl.DataFrame(schema={"h1": pl.UInt64, "h2": pl.UInt64, "len": pl.UInt32, REGION: pl.String})


def write_shards(table: Table, done: Split, work: Path, out: Path) -> None:
    """Pack each shard's folder into ``out/<table>/train-*.parquet``; every shard is written, even empty."""
    manifest = done.manifest
    target = out / table.name
    target.mkdir(parents=True, exist_ok=True)
    for index in range(manifest.shards):
        folder = work / "split" / table.name / f"{index:05d}"
        parts = sorted(folder.glob("*.parquet"))
        frame = pl.concat([pl.read_parquet(p) for p in parts]) if parts else _empty(done.columns)
        packed = pack(frame, table.key)
        packed.write_parquet(
            target / shard_name(index, manifest.shards), compression="zstd"
        )  # pragma: no mutate
        manifest.rows_out += packed.height


def _empty(columns: pl.Schema) -> pl.DataFrame:
    return pl.DataFrame(schema={**columns, REGION: pl.String})


def written(table: Table, out: Path) -> pl.DataFrame:
    """Per (extract, row hash), how many rows the written shards give back."""
    counts = []
    for path in sorted((out / table.name).glob("train-*.parquet")):
        frame = pl.read_parquet(path)
        columns = [c for c in frame.columns if c != REGIONS]
        rows = frame.with_columns(hashes(frame, columns)).select("h1", "h2", REGIONS).explode(REGIONS)
        counts.append(rows.rename({REGIONS: REGION}).group_by(REGION, "h1", "h2").len())
    return pl.concat(counts) if counts else _counts()


def mismatches(upstream: pl.DataFrame, packed: pl.DataFrame) -> pl.DataFrame:
    """The (extract, row hash) whose counts differ between the upstream files and the written shards."""
    keys = [REGION, "h1", "h2"]
    up = upstream.group_by(keys).agg(pl.col("len").sum().alias("upstream"))
    down = packed.group_by(keys).agg(pl.col("len").sum().alias("texts"))
    joined = up.join(down, on=keys, how="full", coalesce=True).fill_null(0)
    return joined.filter(pl.col("upstream") != pl.col("texts"))


def repack(table: Table, files: list[Path], work: Path, out: Path, revision: str = "") -> Manifest:
    """Repack the upstream files of ``table`` into ``out/<table>/`` and check nothing was lost or added."""
    done = split(table, files, work, revision)
    write_shards(table, done, work, out)
    done.manifest.mismatches = mismatches(done.upstream, written(table, out)).height
    return done.manifest


# --- every file of sources/, accounted for ---------------------------------------------------------------

# Where each file of ``sources/`` goes in v5.0. The first matching prefix wins; none matching is an error.
TEXTS = "texts"  # repacked into texts/ by ``repack``
PROVENANCE = "provenance"  # kept byte for byte under provenance/sources/
EXTRACTS = "extracts"  # OSM data: ``georeset extract`` gives it back from the Geofabrik extracts
DERIVED = "derived"  # a re-partition of tables repacked into texts/ (``partitions`` checks it)
FATES = (
    *((f"sources/{table.folder}/", TEXTS) for table in TABLES.values()),
    ("sources/website/polygons/", TEXTS),  # the pages; the polygon columns are EXTRACTS
    ("sources/website/rejections/", EXTRACTS),
    ("sources/wiki/polygons/", EXTRACTS),
    ("sources/description/data/", EXTRACTS),
    ("sources/wiki/language_splits/", DERIVED),
    ("sources/", PROVENANCE),
)


def fate(path: str) -> str:
    """Where a file of ``sources/`` goes in v5.0."""
    for prefix, kind in FATES:
        if path.startswith(prefix):
            return kind
    raise ValueError(f"not a file of sources/: {path}")


def inventory(files: pl.DataFrame) -> pl.DataFrame:
    """Files and bytes of a ``path, size`` listing of ``sources/``, per fate."""
    fates = files.with_columns(fate=pl.col("path").map_elements(fate, return_dtype=pl.String))
    return fates.group_by("fate").agg(files=pl.len(), bytes=pl.col("size").sum()).sort("fate")


def provenance_copies(files: Iterable[str]) -> dict[str, str]:
    """``provenance/sources/<path>`` -> ``sources/<path>`` for every provenance file of ``files``."""
    return {f"provenance/{path}": path for path in files if fate(path) == PROVENANCE}


def keep_provenance(pr: int, listing: Path) -> int:
    """Copy (on the Hub, byte for byte) the provenance files of ``sources/`` into pull request ``pr``.

    ``listing`` (path, size, sha256, ... of every file of ``sources/``) goes along as
    ``provenance/sources/files.csv``, so what ``sources/`` held stays on record. Returns the files copied.
    """
    copies = provenance_copies(pl.read_csv(listing)["path"])
    operations = hub.operations({"provenance/sources/files.csv": listing}, [], copies)
    hub.commit_to_pr(
        REPO, pr, operations, "provenance/sources/: the provenance files of sources/, as they were"
    )
    return len(copies)


# --- sources/wiki/language_splits: the tables again, by language ------------------------------------------

# Each configuration of ``language_splits`` re-partitions one upstream table that ``repack`` keeps.
PARTITIONS = {
    "polygon_document_links_by_language": "wiki/links",
    "wikipedia_documents_by_language": "wikipedia/documents",
    "wikipedia_sections_by_language": "wikipedia/sections",
}


@dataclass
class Partition:
    """How one ``language_splits`` configuration compares with its table in ``texts/``."""

    configuration: str
    table: str
    files: int
    rows: int
    missing: int  # its rows that ``texts/`` does not hold: must be 0 for it to be derived
    extra: list[str]  # its columns the table lacks: must be empty

    @property
    def derived(self) -> bool:
        """Whether the table in ``texts/`` holds every row and column of the configuration."""
        return self.missing == 0 and not self.extra


def partition(configuration: str, files: list[Path], packed: list[Path]) -> Partition:
    """Check that every row of a ``language_splits`` configuration is a row of its table in ``texts/``."""
    table = pl.concat([pl.read_parquet(p) for p in packed]).drop(REGIONS)
    columns = table.schema
    known = hashes(table, columns.names()).unique()
    rows, missing, extra = 0, 0, set()
    for path in files:
        frame = pl.read_parquet(path)
        extra |= set(frame.columns) - set(columns.names())
        frame = align(frame, columns)
        rows += frame.height
        missing += hashes(frame, columns.names()).join(known, on=["h1", "h2"], how="anti").height
    return Partition(configuration, PARTITIONS[configuration], len(files), rows, missing, sorted(extra))


# --- Grid'5000 job: the Hub I/O around the functions above ----------------------------------------------


def publish(table: Table, ref: str, pr: int, work: Path) -> Manifest:  # pragma: no cover
    """Repack one table of ``sources/`` at ``ref`` into pull request ``pr``, only if nothing was lost."""
    revision = hub.revision_of(REPO, ref)
    corpus = hub.snapshot(REPO, revision, work / "corpus", [f"sources/{table.folder}/*"])
    files = sorted((corpus / "sources" / table.folder).glob("*.parquet"))
    out = work / "out"
    manifest = repack(table, files, work / "work", out, revision)
    shutil.rmtree(work / "corpus")
    shutil.rmtree(work / "work")
    record = out / "manifests" / f"{table.name.replace('/', '__')}.json"
    manifest.write(record)
    if not manifest.ok:
        raise SystemExit(
            f"{table.name}: {manifest.lost} rows lost, {manifest.mismatches} mismatches; see {record}"
        )
    staged = {f"texts/{table.name}/{p.name}": p for p in sorted((out / table.name).glob("train-*.parquet"))}
    staged[f"provenance/texts/{table.name}.json"] = record
    hub.add_to_pr(REPO, pr, staged, f"texts/{table.name}: repacked from sources/{table.folder} at {ref}")
    return manifest


def check_partitions(pr: int, ref: str, work: Path) -> list[Partition]:  # pragma: no cover
    """Check each ``language_splits`` configuration against ``texts/`` of pull request ``pr``; report it."""
    splits = hub.snapshot(
        REPO, hub.revision_of(REPO, ref), work / "corpus", ["sources/wiki/language_splits/*"]
    )
    staged = hub.pull_request_revision(REPO, pr)
    texts = hub.snapshot(REPO, staged, work / "pr", [f"texts/{t}/*" for t in PARTITIONS.values()])
    results = []
    for configuration, table in PARTITIONS.items():
        files = sorted((splits / "sources" / "wiki" / "language_splits" / configuration).glob("*/*.parquet"))
        packed = sorted((texts / "texts" / table).glob("train-*.parquet"))
        results.append(partition(configuration, files, packed))
    report = work / "language_splits.json"
    report.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    hub.add_to_pr(REPO, pr, {"provenance/texts/language_splits.json": report}, "language_splits: checked")
    return results
