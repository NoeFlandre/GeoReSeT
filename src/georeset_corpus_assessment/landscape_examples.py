"""Example photos of each landscape-score tenth, to show what the score picks up.

A few shards of the photo dataset are read whole. Each photo whose landscape score
falls inside a tenth's range of scores (from one eval's sample) can stand for that
tenth when its licence allows reuse with credit and its platform has a public page
to credit. Each tenth keeps a few such photos, in a stable hash order, drawn as one
grid with one column per tenth: ``assets/landscape_examples.jpg``. Every photo is
credited, with its licence and page, in ``assets/landscape_examples.csv``.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import polars as pl
from matplotlib.figure import Figure
from PIL import Image

from georeset_corpus_assessment.landscape import EXAMPLES_CREDITS, EXAMPLES_FIGURE
from georeset_corpus_assessment.sampling import stable_key
from georeset_corpus_assessment.worldmap import BACKGROUND, TEXT

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from georeset_corpus_assessment.comparison import Variant

# Shards of the photo dataset's ``data/`` the examples are drawn from, read whole.
EXAMPLE_SHARDS = tuple(
    f"{platform}/shard-{index:05d}.parquet" for platform in ("flickr", "mapillary") for index in range(3)
)
PER_TENTH = 3
TENTHS = 10
# The public page of a photo, by platform: only these platforms can be credited.
SOURCE_PAGES = {
    "flickr": "https://www.flickr.com/photo.gne?id={}",
    "mapillary": "https://www.mapillary.com/app/?pKey={}",
}
THUMBNAIL = 256
SEED = 0


def tenth_ranges(pool: Variant) -> pl.DataFrame:
    """Return the ``bin``, ``score_low`` and ``score_high`` of each tenth of a pool."""
    if pool.landscape is None:
        message = f"{pool.folder} has no landscape tables"
        raise ValueError(message)
    return (
        pool.landscape.scores.filter(
            pl.col("binning") == "decile",
            pl.col("method") == "model",
            pl.col("level") == 1,
        )
        .select("bin", "score_low", "score_high")
        .sort("bin")
    )


def is_open(licence: str | None) -> bool:
    """Say whether a licence allows reuse with credit: CC0, public domain, CC BY."""
    if not licence:
        return False
    words = licence.upper().replace("-", " ").split()
    if words[0] in {"CC0", "PUBLIC", "PDM"}:
        return True
    return words[:2] == ["CC", "BY"] and not {"NC", "ND"} & set(words)


def pick_examples(photos: pl.DataFrame, ranges: pl.DataFrame, per_tenth: int = PER_TENTH) -> pl.DataFrame:
    """Return up to ``per_tenth`` open photos with a page, inside each tenth's range.

    ``photos`` holds ``platform``, ``photo_id``, ``score`` and ``license``;
    ``ranges`` each tenth's ``bin``, ``score_low`` and ``score_high``.
    """
    eligible = photos.filter(
        pl.col("platform").is_in(list(SOURCE_PAGES)),
        pl.col("license").map_elements(is_open, return_dtype=pl.Boolean),
    ).with_columns(
        id=pl.concat_str(["platform", "photo_id"], separator="/"),
        page=pl.struct("platform", "photo_id").map_elements(
            lambda row: SOURCE_PAGES[row["platform"]].format(row["photo_id"]),
            return_dtype=pl.String,
        ),
    )
    placed = (
        eligible.sort("score")
        .join_asof(ranges.sort("score_low"), left_on="score", right_on="score_low")
        .filter(pl.col("score") <= pl.col("score_high"))
        .with_columns(
            key=pl.col("id").map_elements(lambda value: stable_key(SEED, value), return_dtype=pl.UInt64)
        )
    )
    return (
        placed.sort("bin", "key")
        .group_by("bin", maintain_order=True)
        .head(per_tenth)
        .select("bin", "id", "score", "license", "page")
    )


def examples_figure(
    picks: pl.DataFrame,
    images: Mapping[str, bytes],
    tenths: int = TENTHS,
    per_tenth: int = PER_TENTH,
) -> Figure:
    """Draw the picked photos: one column per tenth, lowest scores on the left."""
    figure = Figure(figsize=(1.6 * tenths, 1.7 * per_tenth + 0.8), facecolor=BACKGROUND)
    figure.suptitle(
        "Example photos of each landscape-score tenth (open licences)",
        color=TEXT,
        fontsize=13,
    )
    grid = figure.subplots(per_tenth, tenths, squeeze=False)
    for tenth in range(1, tenths + 1):
        ids = picks.filter(pl.col("bin") == tenth)["id"].to_list()
        for row in range(per_tenth):
            axes = grid[row][tenth - 1]
            axes.set_axis_off()
            if row < len(ids):
                axes.imshow(_thumbnail(images[ids[row]]))
        grid[0][tenth - 1].set_title(_tenth_title(tenth, tenths), color=TEXT, fontsize=11)
    figure.subplots_adjust(wspace=0.03, hspace=0.03, top=0.85)
    return figure


def render_examples(
    picks: pl.DataFrame,
    images: Mapping[str, bytes],
    out_dir: Path,
    tenths: int = TENTHS,
    per_tenth: int = PER_TENTH,
) -> list[Path]:
    """Write the grid and its credits at their dataset paths; return the paths."""
    figure_path, credits_path = out_dir / EXAMPLES_FIGURE, out_dir / EXAMPLES_CREDITS
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    examples_figure(picks, images, tenths, per_tenth).savefig(
        figure_path,
        facecolor=BACKGROUND,
        dpi=150,
        bbox_inches="tight",
        pil_kwargs={"quality": 85},
    )
    picks.rename({"bin": "tenth"}).write_csv(credits_path)
    return [figure_path, credits_path]


def _tenth_title(tenth: int, tenths: int) -> str:
    ends = {1: " (lowest)", tenths: " (highest)"}
    return f"{tenth}{ends.get(tenth, '')}"


def _thumbnail(data: bytes) -> Image.Image:
    """Return the photo cut to its central square, at the thumbnail size."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((THUMBNAIL, THUMBNAIL))
