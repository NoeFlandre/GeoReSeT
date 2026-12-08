"""Read-only: the stored photos with no caption, counted per platform and per shard.

Run:  HF_TOKEN=... python -m georeset_photos gaps
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_photos import hub, layout
from georeset_photos.index import INDEX_PREFIX
from georeset_photos.log import say

if TYPE_CHECKING:
    from georeset_photos.hub import HubApi, HubFs


def _read(fs: HubFs, paths: list[str], columns: list[str]) -> pl.DataFrame:
    """The columns of the Parquet files at `paths`, stacked into one frame."""
    tables: list[pl.DataFrame] = []
    for start in range(0, len(paths), 256):
        batch = hub.read_each(fs, paths[start : start + 256], columns, workers=hub.READ_WORKERS)
        tables += [pl.DataFrame(t) for t in batch]
    return pl.concat(tables) if tables else pl.DataFrame()


def missing_captions(api: HubApi, fs: HubFs, model: str = layout.GEMMA) -> pl.DataFrame:
    """The stored photos (status ok) with no caption from `model`, with their platform and shard."""
    index = _read(fs, hub.list_files(api, INDEX_PREFIX), ["platform", "photo_id", "status", "shard"])
    stored = index.filter(pl.col("status") == "ok")
    captioned = _read(fs, hub.list_files(api, f"captions/{model}/"), ["platform", "photo_id"]).unique()
    return stored.join(captioned, on=["platform", "photo_id"], how="anti").sort(
        ["platform", "shard", "photo_id"]
    )


def main() -> None:  # pragma: no cover
    """Command line: count the stored photos without a caption, per platform."""
    api, fs = hub.connect()
    missing = missing_captions(api, fs)
    say(f"stored photos without a caption: {missing.height:,}")
    say(missing.group_by("platform").agg(pl.len().alias("photos")).sort("platform"))
    say(missing.group_by("shard").agg(pl.len().alias("photos")).sort("photos", descending=True).head(15))


if __name__ == "__main__":
    main()
