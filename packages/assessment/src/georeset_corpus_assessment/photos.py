"""Geotagged photos as eval units: paired captions, EUNIS gold, the sample.

A photo plays the part a sentence plays for the corpus. It is kept when it is
stored, has both captions finished within the token budget, and its point falls
on a classified pixel of the EUNIS raster. Its gold is the single class of that
pixel, from the same raster as the corpus labels. The sample follows the corpus
sampler: round-robin over H3 cells.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.labelling import point_codes
from georeset_corpus_assessment.pool import add_cells
from georeset_corpus_assessment.sampling import round_robin

if TYPE_CHECKING:
    from pathlib import Path

BUDGET_CUT = "length"
# Captioner key -> (name on the card, model repository). The photo dataset keeps each
# model's captions under ``captions/<model name>/`` and writes the model in every row.
CAPTIONERS = {
    "gemma4": ("Gemma 4 E4B-it", "google/gemma-4-E4B-it"),
    "lfm3_vl": ("LFM3-VL-2B", "LiquidAI/LFM3-VL-2B"),
}


def caption_folder(captioner: str) -> str:
    """Return the folder of a captioner's captions: its model's name, without the owner."""
    return CAPTIONERS[captioner][1].rsplit("/", 1)[-1]


def check_captioner(rows: pl.DataFrame, captioner: str) -> pl.DataFrame:
    """Return caption rows unchanged, after checking that the captioner's model wrote them all.

    The photo dataset records the model of each caption, so a photo dataset revision
    captioned by another model fails here instead of being scored under the wrong name.
    """
    expected = CAPTIONERS[captioner][1]
    others = sorted(set(rows["model"].unique().to_list()) - {expected})
    if others:
        msg = f"{captioner} captions must come from {expected}, not {', '.join(map(str, others))}"
        raise ValueError(msg)
    return rows


def _photos_glob(folder: Path, prefix: str, model: str | None = None) -> str:
    stem = f"{prefix}__{model}__*" if model else f"{prefix}__*"
    return str(folder / f"{stem}.parquet")


def stored_index(folder: Path) -> pl.DataFrame:
    """Return one row per stored-or-not photo: platform, id, coordinates, status."""
    files = pl.scan_parquet(_photos_glob(folder, "index"))
    return (
        files.select("platform", "photo_id", "lat", "lon", "status")
        .unique(subset=["platform", "photo_id"], keep="first")
        .collect()
    )


def captions_of(folder: Path, captioner: str) -> pl.DataFrame:
    """Return one captioner's caption rows: platform, id, caption, finish reason."""
    files = pl.scan_parquet(_photos_glob(folder, "captions", caption_folder(captioner)))
    # A shard fetched twice under two names must not pair a photo twice.
    return (
        files.select("platform", "photo_id", "caption", "finish_reason")
        .unique(subset=["platform", "photo_id"], keep="first", maintain_order=True)
        .collect()
    )


def _finished(captions: pl.DataFrame, name: str) -> pl.DataFrame:
    usable = (
        pl.col("caption").is_not_null()
        & (pl.col("caption").str.len_chars() > 0)
        & (pl.col("finish_reason") != BUDGET_CUT)
    )
    return captions.filter(usable).select("platform", "photo_id", pl.col("caption").alias(name))


def paired_photos(index: pl.DataFrame, gemma: pl.DataFrame, lfm: pl.DataFrame) -> pl.DataFrame:
    """Return the stored photos that have both captions finished within the budget."""
    stored = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    ).unique(subset=["platform", "photo_id"], keep="first")
    return (
        stored.join(_finished(gemma, "gemma4"), on=["platform", "photo_id"], how="inner")
        .join(_finished(lfm, "lfm3_vl"), on=["platform", "photo_id"], how="inner")
        .select("platform", "photo_id", "lat", "lon", "gemma4", "lfm3_vl")
    )


def with_gold(photos: pl.DataFrame, codes: list[int | None]) -> pl.DataFrame:
    """Keep the photos whose point is on a classified pixel; the code is their gold."""
    return photos.with_columns(pl.Series("code", codes, dtype=pl.Int64)).filter(pl.col("code").is_not_null())


def gold_codes_of(photos: pl.DataFrame, raster_path: Path) -> pl.DataFrame:
    """Attach the raster code under each photo, dropping photos on nodata."""
    codes = point_codes(photos["lon"].to_list(), photos["lat"].to_list(), raster_path)
    return with_gold(photos, codes)


def eligible_pool(photos: pl.DataFrame) -> pl.DataFrame:
    """Return the id, H3 cell, unit id and gold of each eligible photo, without text."""
    return keyed_photos(photos.with_columns(pl.concat_list([pl.col("code")]))).select(
        "id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon"
    )


def keyed_photos(photos: pl.DataFrame) -> pl.DataFrame:
    """Return each photo's id, H3 cell, unit id, region and point (gold if given)."""
    keyed = add_cells(photos).with_columns(
        unit=pl.concat_str([pl.col("platform"), pl.col("photo_id")], separator="/")
    )
    gold = [pl.col("code").alias("gold_codes")] if "code" in photos.columns else []
    return keyed.select(
        pl.col("unit").alias("id"),
        pl.col("cell"),
        pl.col("unit").alias("polygon_id"),
        *gold,
        pl.col("platform").alias("region"),
        pl.col("lat"),
        pl.col("lon"),
    )


def labelled_head(head: pl.DataFrame, codes: list[int | None], limit: int) -> pl.DataFrame:
    """Keep the ordered photos that have a code, the first ``limit``, as gold.

    Positions are renumbered from 0 so the work items stay contiguous blocks.
    """
    return (
        head.with_columns(pl.Series("code", codes, dtype=pl.Int64))
        .filter(pl.col("code").is_not_null())
        .head(limit)
        .with_columns(pl.concat_list([pl.col("code")]).alias("gold_codes"))
        .drop("code", "position")
        .with_row_index("position")
        .with_columns(pl.col("position").cast(pl.Int64))
    )


def sampled_order(pool: pl.DataFrame, texts: pl.DataFrame, seed: int, limit: int) -> pl.DataFrame:
    """Return the first ``limit`` photos in round-robin order, with both captions."""
    order = round_robin(pool, seed).head(limit)
    return order.join(texts, on="id", how="left")


def texts_of(photos: pl.DataFrame) -> pl.DataFrame:
    """Return id and both captions for each photo."""
    return photos.select(
        pl.concat_str([pl.col("platform"), pl.col("photo_id")], separator="/").alias("id"),
        "gemma4",
        "lfm3_vl",
    )


def for_captioner(order: pl.DataFrame, captioner: str) -> pl.DataFrame:
    """Return the order with one captioner's text, in the layout the workers read."""
    return order.select(
        "id",
        pl.col(captioner).alias("text"),
        "region",
        "polygon_id",
        "cell",
        "lat",
        "lon",
        "gold_codes",
        "round",
        "position",
    )
