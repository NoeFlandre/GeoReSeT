"""One-off: one row per stored photo in ``data/`` (GeoReSeT#311).

Up to v4.1 the shards of ``data/`` held 33,521 rows too many: copies of 6,453 photos (one Flickr download
wrote them into several shards; the index names the one shard each photo is in) and the rows of the 8,453
dead links (HTTP 404 or 410), which have no image. The index keeps every link, dead or not.

Each shard's row count (from its footer) is checked against the index: when it is not the number of stored
photos the index puts in it, the shard is read at a pinned commit, keeps only those photos (the first row of
each) in its order and its compression, and goes to a pull request on the dataset (``refs/pr/N``). Remove this
module once it is merged.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from georeset_common.log import say

from georeset_photos import hub, shards
from georeset_photos.config import job_work

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_photos.hub import HubApi, HubFs, Revision

KEYS = ("platform", "photo_id")
STORED = "ok"
BATCH = 16  # shards read at once, about 40 MB each
COMMIT_BYTES = 8_000_000_000


def stored(index: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The stored photos of each shard, by the index: shard -> its (platform, photo_id)."""
    rows = index.filter(pl.col("status") == STORED).select("shard", *KEYS)
    return {str(shard): frame.drop("shard") for (shard,), frame in rows.group_by("shard")}


def kept(table: pa.Table, photos: pl.DataFrame) -> pa.Table:
    """The rows of `table` that are `photos`, the first of each, in their order; refused if one is missing."""
    frame = pl.DataFrame(table.select(list(KEYS))).with_row_index("_row")
    rows = frame.join(photos, on=list(KEYS), how="semi").unique(list(KEYS), keep="first").sort("_row")
    if rows.height != photos.height:
        msg = f"{photos.height - rows.height:,} stored photos are missing from the shard"
        raise ValueError(msg)
    return table.take(rows["_row"].to_arrow())


def _rows(fs: HubFs, path: str, revision: Revision) -> int:
    """The row count of a shard at `revision`, from its footer."""
    with hub.open_file(fs, path, revision=revision) as handle:
        return int(pq.ParquetFile(handle).metadata.num_rows)


def _read(fs: HubFs, path: str, revision: Revision) -> tuple[pa.Table, str]:
    """A shard at `revision`, and the compression it was written with."""
    with hub.open_file(fs, path, revision=revision) as handle:
        file = pq.ParquetFile(handle)
        return file.read(), file.metadata.row_group(0).column(0).compression


def off(paths: list[str], rows: list[int], photos: dict[str, pl.DataFrame]) -> list[str]:
    """The shards among `paths` whose row count is not the number of stored photos the index puts in them."""
    return [path for path, count in zip(paths, rows, strict=True) if count != _photos(photos, path).height]


def _photos(photos: dict[str, pl.DataFrame], path: str) -> pl.DataFrame:
    """The stored photos of the shard at `path` (``data/<shard>``), none if the index puts none in it."""
    return photos.get(path.removeprefix("data/"), pl.DataFrame(schema=dict.fromkeys(KEYS, pl.String)))


def run(
    api: HubApi,
    fs: HubFs,
    index: pl.DataFrame,
    *,
    revision: Revision,
    pr: str,
    part: tuple[int, int],
    work: Path,
) -> dict[str, int]:
    """Rewrite the shards of `part` that hold more than their stored photos, into the pull request `pr`.

    Returns the shards rewritten and the rows dropped.
    """
    photos = stored(index)
    paths = [p for p in hub.list_files(api, "data/", revision=revision) if shards.in_part(p, part)]
    todo = off(paths, hub.each(paths, lambda p: _rows(fs, p, revision)), photos)
    message = "data/: one row per stored photo (GeoReSeT#311)"
    buffer = hub.CommitBuffer(api, message, limit=COMMIT_BYTES, revision=pr)
    total: Counter[str] = Counter()
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        for path, (table, compression) in zip(
            batch, hub.each(batch, lambda p: _read(fs, p, revision)), strict=True
        ):
            out = kept(table, _photos(photos, path))
            local = work / path
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(out, local, compression=compression.lower())
            buffer.add(local, path)
            total.update(shards=1, dropped=table.num_rows - out.num_rows)
        say(f"data: {start + len(batch):,} of {len(todo):,} shards to rewrite")
    buffer.flush()
    return dict(total)


def main(*, revision: str, pr: str, part: tuple[int, int]) -> None:  # pragma: no cover
    """Command line: one row per stored photo in the shards of `part`, read at `revision`, into `pr`."""
    api, fs = hub.connect()
    work = job_work("dedupe")
    root = hub.download_folders(["index"], work / "index", hub.Revision(revision))
    index = pl.read_parquet(root / "index" / "**" / "*.parquet", columns=["shard", "status", *KEYS])
    say(run(api, fs, index, revision=hub.Revision(revision), pr=pr, part=part, work=work / "out"))
