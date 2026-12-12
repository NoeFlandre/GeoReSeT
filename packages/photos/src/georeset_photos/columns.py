"""One-off clean-up of the photo columns of ``data/`` and ``index/`` for v4.0 (GeoReSeT#311).

Each file is read at a pinned commit of the dataset and rewritten:

* ``origin``, ``scene_id``, ``cluster_id`` and ``url_expires`` are removed (leftovers of an earlier clustering
  and of signed links);
* ``url`` is the photo's public link (`links.public`);
* ``country`` and ``continent`` come from the coordinates, for every platform (`countries.place`).

Every other column is checked to be unchanged, and each file keeps its rows, its order and its compression.
The files go to a pull request on the dataset (``refs/pr/N``, see `hub.open_pr`): its owner reviews and
merges it. Remove this module once the v4.0 tag is set.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from georeset_common.log import say

from georeset_photos import countries, hub, links, shards
from georeset_photos.config import job_work
from georeset_photos.schema import SCHEMA

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_photos.hub import HubApi, HubFs, Revision

DROPPED = ("origin", "scene_id", "cluster_id", "url_expires")
CHANGED = ("url", "country", "continent")
FOLDERS = {"data": SCHEMA, "index": None}  # the folders to clean, with the schema their files take
BATCH = 16  # files read at once: each is held in memory, about 40 MB for a shard of `data/`
COMMIT_BYTES = 8_000_000_000  # about 75 commits for the 747 GB of `data/`, within the Hub's hourly limit
TITLE = "v4.0: clean the photo columns (GeoReSeT#311)"
DESCRIPTION = (
    "Removes `origin`, `scene_id`, `cluster_id` and `url_expires` from `data/` and `index/`, gives each "
    "photo its public `url` (its page for Mapillary, Wikimedia Commons for Wikimedia, empty for the camera "
    "traps), and computes `country` and `continent` from the coordinates for every platform with Natural "
    "Earth v5.1.2. "
    "Every other column is unchanged. Made by `georeset-photos clean-columns` "
    "(https://github.com/NoeFlandre/GeoReSeT/issues/311)."
)


def kept(names: list[str]) -> list[str]:
    """The columns that the clean-up leaves as they are."""
    return [name for name in names if name not in (*DROPPED, *CHANGED)]


def clean(
    table: pa.Table, schema: pa.Schema | None = None, wikimedia: pl.DataFrame | None = None
) -> tuple[pa.Table, dict[str, int]]:
    """`table` without the dropped columns, with public links and placed photos; and how many values changed.

    With `schema` (the photo shards) the table takes it, metadata included; without it (the index) each column
    keeps its type and the table has no metadata.
    """
    photos = pl.DataFrame(table.select(["platform", "photo_id", "url", "lat", "lon"]))
    placed = countries.place(links.public(photos, _commons(wikimedia)))
    out = table.drop_columns([name for name in DROPPED if name in table.column_names])
    old = pl.DataFrame(table.select(list(CHANGED)))
    counts = {"rows": table.num_rows}
    for name in CHANGED:
        index = out.schema.get_field_index(name)
        field = out.schema.field(name)
        out = out.set_column(index, field, placed[name].to_arrow().cast(field.type))
        counts[name] = int(old[name].ne_missing(placed[name]).sum())
    out = out.cast(schema) if schema else out.replace_schema_metadata(None)
    same_rows(table, out)
    return out, counts


def _commons(wikimedia: pl.DataFrame | None) -> pl.DataFrame:
    """The Wikimedia links given, or the pinned ones."""
    return links.wikimedia_links() if wikimedia is None else wikimedia


def same_rows(old: pa.Table, new: pa.Table) -> None:
    """Raise ``ValueError`` unless `new` has the rows of `old`, with their values outside the changed ones."""
    if old.num_rows != new.num_rows:
        raise ValueError(f"{old.num_rows:,} rows became {new.num_rows:,}")
    names = kept(new.column_names)
    differ = [name for name in names if not new[name].equals(old[name].cast(new[name].type))]
    if differ:
        raise ValueError(f"columns changed: {', '.join(differ)}")


def _read(fs: HubFs, path: str, revision: Revision) -> tuple[pa.Table, str]:
    """A file at `revision`, and the compression it was written with."""
    with hub.open_file(fs, path, revision=revision) as handle:
        file = pq.ParquetFile(handle)
        return file.read(), file.metadata.row_group(0).column(0).compression


def run(
    api: HubApi, fs: HubFs, folder: str, *, revision: Revision, pr: str, part: tuple[int, int], work: Path
) -> dict[str, int]:
    """Clean the files of `folder` in `part`, read at `revision`, and commit them to the pull request `pr`.

    Returns how many files, rows and values of each changed column there were.
    """
    paths = [p for p in hub.list_files(api, f"{folder}/", revision=revision) if shards.in_part(p, part)]
    wikimedia = links.wikimedia_links()
    message = f"{folder}/: clean the photo columns (GeoReSeT#311)"
    buffer = hub.CommitBuffer(api, message, limit=COMMIT_BYTES, revision=pr)
    total: Counter[str] = Counter()
    for start in range(0, len(paths), BATCH):
        batch = paths[start : start + BATCH]
        for path, (table, compression) in zip(
            batch, hub.each(batch, lambda p: _read(fs, p, revision)), strict=True
        ):
            out, counts = clean(table, FOLDERS[folder], wikimedia)
            local = work / path
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(out, local, compression=compression.lower())
            buffer.add(local, path)
            total.update(counts, files=1)
        say(f"{folder}: {start + len(batch):,} of {len(paths):,} files")
    buffer.flush()
    return dict(total)


def main(*, folder: str, revision: str, pr: str | None, part: tuple[int, int]) -> None:  # pragma: no cover
    """Command line: open the pull request (no ``pr``), or clean one part of a folder into it."""
    api, fs = hub.connect()
    if pr is None:
        say(hub.open_pr(api, TITLE, DESCRIPTION))
        return
    say(run(api, fs, folder, revision=hub.Revision(revision), pr=pr, part=part, work=job_work("columns")))
