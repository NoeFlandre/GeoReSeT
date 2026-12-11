"""``sources/extracts.csv``: one record per source and Geofabrik extract, the same columns for every source.

The three upstream datasets each recorded their runs in their own shape, kept unchanged in their folders:

- description: ``manifests/<extract>.manifest.json``, one per extract, with the input's SHA-256;
- website: ``manifests/sources.json``, one list, with the input's size and modification time but no hash;
- wiki: ``manifests/processed_pbfs.json``, one dict by region, with the input's file name only.

``table`` reads them into one table: for each source and extract, the input extract of the Geofabrik snapshot
(``extracts.csv`` of ``osm-geofabrik-raw-pbf-extracts``) and the polygon file the source wrote from it.
``input_matched_by`` says what ties the source's record to the snapshot's file: its SHA-256 (description),
its size and modification time, the same as description's (website), or its name alone (wiki). A recorded
value that differs from the snapshot, or a source without every extract of it, is an error.

    georeset sources-extracts --out extracts.csv
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl

SCHEMA = pl.Schema(
    {
        "source": pl.String,
        "extract": pl.String,  # the file name without .osm.pbf
        "input_file": pl.String,
        "input_sha256": pl.String,
        "input_size_bytes": pl.Int64,
        "input_matched_by": pl.String,  # sha256, size_mtime or name
        "polygons_file": pl.String,  # path in the Corpus dataset
        "polygons_sha256": pl.String,
        "polygons": pl.Int64,  # rows of polygons_file
        "started_at": pl.String,  # as the source recorded it; empty when it did not
        "finished_at": pl.String,
        "manifest": pl.String,  # the upstream record the row was read from
    }
)

DESCRIPTION = "sources/description/manifests"
WEBSITE = "sources/website/manifests/sources.json"
WIKI = "sources/wiki/manifests/processed_pbfs.json"
SUFFIX = ".osm.pbf"
FIELDS = ("sha256", "size_bytes", "mtime_ns")  # what a source may record about its input

Record = dict[str, str | int | None]
Facts = dict[str, Any]  # what a source recorded about its input: name, and some of FIELDS


def _description(corpus: Path) -> Iterator[tuple[Record, Facts]]:
    """Each extract's record, and what it says about its input."""
    for path in sorted((corpus / DESCRIPTION).glob("*.manifest.json")):
        manifest = json.loads(path.read_text())
        output = manifest["output"]
        yield (
            {
                "input_file": manifest["source"]["name"],
                "input_matched_by": "sha256",
                "polygons_file": f"sources/description/data/{output['name']}",
                "polygons_sha256": output["sha256"],
                "polygons": manifest["counts"]["included_rows"],
                "started_at": manifest["started_at"],
                "finished_at": manifest["completed_at"],
                "manifest": f"{DESCRIPTION}/{path.name}",
            },
            manifest["source"],
        )


def _website(corpus: Path) -> Iterator[tuple[Record, Facts]]:
    for entry in json.loads((corpus / WEBSITE).read_text()):
        name = entry["filename"]
        yield (
            {
                "input_file": name,
                "input_matched_by": "size_mtime",
                "polygons_file": f"sources/website/polygons/{name.removesuffix(SUFFIX)}.parquet",
                "polygons_sha256": entry["public_shard_sha256"],
                "polygons": entry["public_row_count"],
                "started_at": entry["started_at"],
                "finished_at": entry["finished_at"],
                "manifest": WEBSITE,
            },
            {"name": name, "size_bytes": entry["size_bytes"], "mtime_ns": entry["mtime_ns"]},
        )


def _wiki(corpus: Path) -> Iterator[tuple[Record, Facts]]:
    regions = json.loads((corpus / WIKI).read_text())["regions"]
    for region in regions.values():
        polygons = region["polygons_path"]
        yield (
            {
                "input_file": region["source_pbf"],
                "input_matched_by": "name",
                "polygons_file": f"sources/wiki/{polygons}",
                "polygons_sha256": region["file_hashes"][polygons],
                "polygons": region["row_counts"]["polygons"],
                "started_at": None,
                "finished_at": None,
                "manifest": WIKI,
            },
            {"name": region["source_pbf"]},
        )


def _check(source: str, records: list[tuple[Record, Facts]], reference: dict[str, Facts]) -> None:
    """Fail unless the source has each extract of ``reference`` once, with the input facts given there."""
    if bad := _missing_or_twice(records, reference) | _differing(records, reference):
        raise ValueError(f"{source}: {', '.join(sorted(bad))}: not as in the snapshot")


def _missing_or_twice(records: list[tuple[Record, Facts]], reference: dict[str, Facts]) -> set[str]:
    counts = Counter(str(facts["name"]) for _, facts in records)
    return set(reference).symmetric_difference(counts) | {name for name, count in counts.items() if count > 1}


def _differing(records: list[tuple[Record, Facts]], reference: dict[str, Facts]) -> set[str]:
    return {str(facts["name"]) for _, facts in records if _differs(facts, reference)}


def _differs(facts: Facts, reference: dict[str, Facts]) -> bool:
    expected = reference.get(facts["name"], {})
    return any(value != expected.get(key) for key, value in facts.items() if key in FIELDS)


def _reference(snapshot: dict[str, Facts], description: list[tuple[Record, Facts]]) -> dict[str, Facts]:
    """Each extract's facts: SHA-256 and size from the snapshot, modification time from description."""
    mtimes = {facts["name"]: facts["mtime_ns"] for _, facts in description}
    return {
        name: {"sha256": row["sha256"], "size_bytes": row["size_bytes"], "mtime_ns": mtimes.get(name)}
        for name, row in snapshot.items()
    }


def table(corpus: Path, index: Path) -> pl.DataFrame:
    """The records of the three sources in ``corpus`` (a download of the Corpus), against ``index``.

    ``index`` is the snapshot's ``extracts.csv``: ``file``, ``sha256`` and ``size_bytes`` of each extract.
    A website input is checked against description's modification time, the only fact the snapshot lacks.
    """
    snapshot = {row["file"]: row for row in pl.read_csv(index).iter_rows(named=True)}
    records = {
        "description": list(_description(corpus)),
        "website": list(_website(corpus)),
        "wiki": list(_wiki(corpus)),
    }
    reference = _reference(snapshot, records["description"])
    for source, kept in records.items():
        _check(source, kept, reference)
    rows = [_row(source, record, snapshot) for source, kept in records.items() for record, _ in kept]
    return pl.DataFrame(rows, schema=SCHEMA).sort("source", "extract")


def _row(source: str, record: Record, snapshot: dict[str, Facts]) -> Record:
    file = str(record["input_file"])
    extract = snapshot[file]
    return {
        "source": source,
        "extract": file.removesuffix(SUFFIX),
        "input_file": file,
        "input_sha256": extract["sha256"],
        "input_size_bytes": extract["size_bytes"],
    } | record


def write(corpus: Path, index: Path, out: Path) -> pl.DataFrame:
    """Write ``table`` to ``out`` (CSV) and return it."""
    frame = table(corpus, index)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(out)
    return frame
