"""How alike the two captions of each photo are, against random pairs: the numbers and figures of the card.

`caption_similarity` (see `caption_similarity`) is the cosine of a photo's Gemma and LFM caption embeddings.
Alone it has no scale: two captions in the same style look alike even when they describe different photos. So
each photo is also scored against a random other photo: its Gemma embedding against the LFM embedding of a
photo drawn from the same pair of files (one platform), by one generator seeded with SEED, platforms and files
in name order. The gap between the two is the agreement.

`summary` gathers what the card shows: the photos and both means (all platforms pooled), a table per platform,
the EXTREMES most and least similar pairs with the opening of both captions, and how low similarity meets the
captions that do not call the image a photograph (`calls_photo`). `main` writes it to
dataset/caption_agreement.json, with two figures: a histogram of both cosines, each mean a red line, and a
world map of the mean per H3 cell. The card reads them.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m georeset_photos caption-agreement
      (downloads both caption embedding folders, the captions and the index, about 41 GB, at one revision)
"""

from __future__ import annotations

import json
import textwrap
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from georeset_common.log import say
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from georeset_photos import caption_similarity, hub, layout, maps
from georeset_photos.caption_similarity import KEYS, cosine, joined
from georeset_photos.config import work_root

if TYPE_CHECKING:
    from pathlib import Path

SEED = 0
EXTREMES = 10  # pairs shown at each end
OPENING_WIDTH = 111  # characters of a caption's opening in the extremes table, " …" included
PHOTO_WINDOW = 160  # a caption "calls it a photo" when its first PHOTO_WINDOW characters say "photo"
LOW = 0.6  # "low similarity", for the comparison with the captions that do not call it a photo
MIN_PHOTOS = 5  # photos an H3 cell (resolution 5) needs to be drawn on the map
SAME_COLOUR = maps.RAMP[3]
RANDOM_COLOUR = "#b4b2ac"
MEAN_COLOUR = "#d62728"
SCHEMA = pl.Schema(
    {
        "platform": pl.String,
        "photo_id": pl.String,
        "caption_similarity": pl.Float32,
        "random_pair": pl.Float32,
    }
)


def _value(frame: pl.DataFrame, expression: pl.Expr) -> float:
    """The number an aggregate `expression` gives over `frame`, 0.0 when there is none (no rows)."""
    return float(frame.select(expression).item() or 0.0)


def pair(gemma: pl.DataFrame, lfm: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """SCHEMA per photo in both frames, in Gemma's order: its own pair and a random pair drawn by `rng`."""
    keys, left, right = joined(gemma, lfm)
    drawn = right[rng.permutation(len(right))]
    return keys.with_columns(
        caption_similarity=pl.Series(cosine(left, right)), random_pair=pl.Series(cosine(left, drawn))
    ).cast(dict(SCHEMA))


def measure(folder: Path, seed: int = SEED) -> pl.DataFrame:
    """`pair` of every photo of a local copy of `caption_embeddings/`, one Gemma file at a time."""
    rng = np.random.default_rng(seed)
    frames = [pair(gemma, lfm, rng) for gemma, lfm in caption_similarity.file_pairs(folder)]
    return pl.concat([pl.DataFrame(schema=SCHEMA), *frames])


def by_platform(scores: pl.DataFrame) -> pl.DataFrame:
    """Per platform, by decreasing mean: photos, and the mean, median and 5th percentile of both cosines."""
    similarity = pl.col("caption_similarity")
    return (
        scores.group_by("platform")
        .agg(
            photos=pl.len(),
            mean=similarity.mean(),
            median=similarity.median(),
            p05=similarity.quantile(0.05),
            random_pair_mean=pl.col("random_pair").mean(),
        )
        .sort("mean", "platform", descending=[True, False])
    )


def extremes(scores: pl.DataFrame, n: int = EXTREMES) -> pl.DataFrame:
    """The `n` most similar photos (most first), then the `n` least similar (least first), with `end`."""
    ranked = scores.sort("caption_similarity", *KEYS)
    return pl.concat(
        [
            ranked.tail(n).reverse().with_columns(end=pl.lit("most")),
            ranked.head(n).with_columns(end=pl.lit("least")),
        ]
    )


def opening(text: str) -> str:
    """The opening of a caption, cut at a word to OPENING_WIDTH characters, without a dangling comma."""
    short = textwrap.shorten(text, OPENING_WIDTH, placeholder=" …")
    if short != " ".join(text.split()):
        short = short.removesuffix(" …").rstrip(",;:.") + " …"
    return short


def calls_photo() -> pl.Expr:
    """Whether `caption` says "photo" in its first PHOTO_WINDOW characters (its opening names the medium)."""
    return pl.col("caption").str.slice(0, PHOTO_WINDOW).str.to_lowercase().str.contains("photo")


def medium(scores: pl.DataFrame, flags: pl.DataFrame) -> dict[str, Any]:
    """How low similarity meets the captions Gemma does not open by calling a photograph.

    `flags` has KEYS, `gemma_photo` and `lfm_photo` (`calls_photo` of each caption). The counts are of photos
    with both caption embeddings.
    """
    both = scores.join(flags, on=KEYS, how="inner")
    not_photo = both.filter(~pl.col("gemma_photo"))
    low = both.filter(pl.col("caption_similarity") < LOW)
    low_not_photo = int((~low["gemma_photo"]).sum())
    return {
        "gemma_not_photo": not_photo.height,
        "lfm_photo_share": _value(not_photo, pl.col("lfm_photo").mean()),
        "low": low.height,
        "low_not_photo_share": low_not_photo / low.height if low.height else 0.0,
        "not_photo_low_share": low_not_photo / not_photo.height if not_photo.height else 0.0,
    }


def summary(scores: pl.DataFrame, captions: pl.DataFrame, n: int = EXTREMES) -> dict[str, Any]:
    """What the card shows, as plain JSON values.

    `captions` has KEYS, `gemma_photo` and `lfm_photo` for every photo, and the caption texts `gemma` and
    `lfm` at least for the `extremes`.
    """
    picks = extremes(scores, n).join(captions.select(*KEYS, "gemma", "lfm"), on=KEYS, how="left")
    return {
        "photos": scores.height,
        "mean": _value(scores, pl.col("caption_similarity").mean()),
        "random_mean": _value(scores, pl.col("random_pair").mean()),
        "platforms": by_platform(scores).to_dicts(),
        "extremes": [
            {**row, "gemma": opening(row["gemma"] or ""), "lfm": opening(row["lfm"] or "")}
            for row in picks.select("end", *KEYS, "caption_similarity", "gemma", "lfm").to_dicts()
        ],
        "medium": medium(scores, captions.select(*KEYS, "gemma_photo", "lfm_photo")),
    }


def write_summary(data: dict[str, Any], path: Path) -> Path:
    """Write `summary` to `path` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def histogram(scores: pl.DataFrame, path: Path) -> Path:
    """Both cosines of every photo, all platforms pooled, as two overlaid histograms, each mean a red line."""
    low = _value(scores, pl.min_horizontal(pl.col("caption_similarity", "random_pair").min()))
    bins = np.linspace(np.floor(low * 20) / 20, 1.0, 121).tolist()
    fig = Figure(figsize=(8, 4.5), dpi=maps.DPI, facecolor=maps.SURFACE)
    ax = fig.add_subplot()
    ax.set_facecolor(maps.SURFACE)
    for column, colour, label, line in (
        ("random_pair", RANDOM_COLOUR, "random pair, same platform", "--"),
        ("caption_similarity", SAME_COLOUR, "same photo", "-"),
    ):
        mean = _value(scores, pl.col(column).mean())
        ax.hist(scores[column].to_numpy(), bins=bins, color=colour, alpha=0.85, label=label)
        ax.axvline(mean, color=MEAN_COLOUR, linestyle=line, linewidth=1.5, label=f"{label}, mean {mean:.3f}")
    ax.set_xlabel("cosine of the Gemma and LFM caption embeddings")
    ax.set_ylabel("photos")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return maps.save_figure(fig, path)


def cell_means(scores: pl.DataFrame, points: pl.DataFrame, min_photos: int = MIN_PHOTOS) -> pl.DataFrame:
    """Per H3 cell (maps.CELL_RESOLUTION) with at least `min_photos` photos: `photos` and `mean` similarity.

    `points` has KEYS, `lat` and `lon`.
    """
    placed = maps.with_h3_cells(scores.join(points.select(*KEYS, "lat", "lon"), on=KEYS, how="inner"))
    return (
        placed.group_by("h3_cell")
        .agg(photos=pl.len(), mean=pl.col("caption_similarity").mean())
        .filter(pl.col("photos") >= min_photos)
        .sort("h3_cell")
    )


def similarity_map(scores: pl.DataFrame, points: pl.DataFrame, path: Path) -> Path:
    """The mean similarity per H3 cell, coloured between its 2nd and 98th percentiles over the cells."""
    cells = cell_means(scores, points)
    means = cells["mean"].to_numpy()
    low, high = np.percentile(means, [2, 98]) if len(means) else (0.0, 1.0)
    norm = Normalize(vmin=float(low), vmax=float(max(high, low + 1e-6)))
    cmap = LinearSegmentedColormap.from_list("ramp", maps.RAMP)
    fig, ax = maps.new_figure()
    maps.draw_land(ax)
    maps.draw_cells(ax, cells["h3_cell"].to_numpy(), cmap(norm(means)))
    maps.set_extent(ax)
    fig.colorbar(ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", fraction=0.04)
    maps.add_caption(
        fig,
        f"Mean cosine of the two caption embeddings per H3 cell (resolution {maps.CELL_RESOLUTION}), cells "
        f"with at least {MIN_PHOTOS} photos. Light grey: land with no value.",
    )
    return maps.save_figure(fig, path)


def read_captions(folder: Path, picks: pl.DataFrame) -> pl.DataFrame:
    """KEYS, `gemma_photo` and `lfm_photo` of every caption of a local copy of `captions/`, file by file.

    The texts (`gemma`, `lfm`) are kept for the photos of `picks` only: never all captions in memory.
    """
    frames = {}
    for key, model in (("gemma", layout.GEMMA), ("lfm", layout.LFM)):
        parts = [
            pl.read_parquet(path, columns=[*KEYS, "caption"])
            .with_columns(**{f"{key}_photo": calls_photo()})
            .join(picks.select(*KEYS, keep=pl.lit(True)), on=KEYS, how="left")
            .select(*KEYS, f"{key}_photo", **{key: pl.when(pl.col("keep")).then(pl.col("caption"))})
            for path in sorted((folder / model).glob("*/*.parquet"))
        ]
        frames[key] = pl.concat(parts).unique(KEYS, keep="first")
    return frames["gemma"].join(frames["lfm"], on=KEYS, how="inner")


def main() -> None:  # pragma: no cover
    """Measure every photo, then write the card's summary and figures into dataset/."""
    work = work_root()
    revision = hub.Revision(hub.connect()[0].dataset_info(hub.REPO, revision=hub.MAIN).sha or hub.MAIN)
    scores = measure(caption_similarity.download(work, revision))
    local = hub.download_folders(["captions", "index"], work / "caption-agreement-hub", revision)
    captions = read_captions(local / "captions", extremes(scores))
    points = pl.scan_parquet(local / "index" / "*.parquet").select(*KEYS, "lat", "lon").collect()
    data = {
        "revision": revision,
        "measured": datetime.now(UTC).date().isoformat(),
        **summary(scores, captions),
    }
    card_dir = maps.ASSETS.parent
    write_summary(data, card_dir / layout.CAPTION_AGREEMENT)
    histogram(scores, card_dir / layout.CAPTION_AGREEMENT_HISTOGRAM)
    similarity_map(scores, points, card_dir / layout.CAPTION_AGREEMENT_MAP)
    mean, random = data["mean"], data["random_mean"]
    say(f"caption agreement: {data['photos']:,} photos, mean {mean:.3f}, random pairs {random:.3f}")
