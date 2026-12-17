# /// script
# requires-python = ">=3.11"
# dependencies = ["pampa-common[maps]", "huggingface_hub>=0.34", "pyarrow>=21"]
#
# [tool.uv.sources]
# pampa-common = { path = "../..", editable = true }
# ///
"""The three maps and the score chart of the iNaturalist Landscape Filtering card.

Resolution 5 (about 250 km²) is the resolution of the dataset's `h3_cell`, of its cap of 1,000
photos per cell and of `state/diversity.parquet`, so each map shows the values as computed, with
no second averaging. All three cover all photos of the `all` config, not a threshold subset.

- map.png: photos per cell, from `h3_cell` of `data/all`.
- diversity.png: `diversity` of `state/diversity.parquet` (mean cosine distance between the
  SigLIP2 embeddings of 50 photos of the cell; cells with fewer than 20 photos have no value).
- look.png: `pc1`-`pc3` of `state/diversity.parquet` as red, green and blue.
- scores.png: the histogram of `score_contrast` over all photos of `data/all`, with each threshold
  and the photos its config keeps (the row count of `data/landscape_min_*`).
The maps have the look of every PAMPA map (`pampa_common.worldmap`): land with no value is light grey.

Run:  uv run --script maps.py OUTPUT_DIR [--revision REV]
Reads only the columns and footers it needs from NoeFlandre/inat-landscape-filtering on the Hub.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from matplotlib.figure import Figure

from pampa_common import worldmap

if TYPE_CHECKING:
    from collections.abc import Iterable

REPO = "NoeFlandre/inat-landscape-filtering"
CAP = 1000
PER_CELL, MIN_PHOTOS = 50, 20  # the parameters of state/diversity.parquet
LEGENDS = {
    "map.png": f"Photos per H3 cell (resolution 5, about 250 km²), all photos, at most {CAP:,} per cell",
    "diversity.png": (
        f"Visual diversity per H3 cell (resolution 5): mean cosine distance between the SigLIP2 "
        f"embeddings of {PER_CELL} photos of the cell, all photos"
    ),
    "look.png": (
        "What the photos show per H3 cell (resolution 5), all photos: the 3 first principal components\n"
        f"of the mean SigLIP2 embedding of {PER_CELL} photos as red, green and blue "
        "(similar colours: similar photos)"
    ),
}

LEVELS = 11  # bins of each binned map
THRESHOLDS = (0.04, 0.06, 0.08)  # the `score_contrast` threshold of each landscape_min config
SCORE_BINS = np.linspace(-0.25, 0.25, 71)  # bins of the score chart, about 0.007 wide


def quantile_bounds(values: np.ndarray, bins: int) -> list[float]:
    """Edges of `bins` bins with the same count of values (fewer if values repeat)."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    return [*edges[:-1].tolist(), float(np.nextafter(edges[-1], np.inf))]


def range_labels(bounds: list[float]) -> list[str]:
    """One label per bin, as a range, with as many decimals as it takes to tell bins apart."""
    for digits in range(2, 6):
        labels = [f"{lo:.{digits}f}-{hi:.{digits}f}" for lo, hi in pairwise(bounds)]
        if len(set(labels)) == len(labels):
            return labels
    return labels


def unit_range(values: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    """Each column scaled to [0, 1] between its `low` and `high` percentiles, clipped."""
    lo, hi = np.percentile(values, [low, high], axis=0)
    scaled = np.divide(values - lo, hi - lo, out=np.zeros(values.shape), where=hi > lo)
    return np.clip(scaled, 0, 1)


# --- Drawing ---------------------------------------------------------------------


def config(threshold: float) -> str:
    """The name of the config that keeps the photos at or above `threshold`: 0.04 is landscape_min_0_04."""
    return "landscape_min_" + f"{threshold:.2f}".replace(".", "_")


def score_histogram(batches: Iterable[np.ndarray]) -> np.ndarray:
    """Photos per bin of `SCORE_BINS`, summed over batches of `score_contrast` values."""
    counts = np.zeros(len(SCORE_BINS) - 1, dtype=np.int64)
    for batch in batches:
        counts += np.histogram(np.asarray(batch), SCORE_BINS)[0]
    return counts


def draw_scores(counts: np.ndarray, kept: dict[float, int], path: Path) -> Path:
    """The histogram of `score_contrast`, each threshold a line labelled with the photos its config keeps."""
    fig = Figure(figsize=(11, 4.6), dpi=150, facecolor=worldmap.SURFACE)
    ax = fig.add_subplot()
    ax.set_facecolor(worldmap.SURFACE)
    ax.stairs(counts, SCORE_BINS, fill=True, color=worldmap.ACCENT, edgecolor=worldmap.SURFACE, linewidth=0.5)
    top = counts.max()
    for step, (threshold, photos) in enumerate(sorted(kept.items())):
        ax.axvline(threshold, color=worldmap.CONTRAST, linewidth=1.5)
        ax.annotate(
            f"≥ {threshold:.2f}: {photos:,} photos",
            (threshold, top * (0.95 - 0.18 * step)),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=worldmap.CONTRAST,
            fontsize=11,
            bbox={"facecolor": worldmap.SURFACE, "edgecolor": "none", "pad": 2},
        )
    ax.set_xlim(SCORE_BINS[0], SCORE_BINS[-1])
    ax.set_xlabel("score_contrast (linear scale)", color=worldmap.TEXT_SECONDARY, fontsize=11)
    ax.tick_params(colors=worldmap.TEXT_SECONDARY, labelsize=10)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    return worldmap.save(fig, path)


def draw(
    out: Path,
    h3_cells: np.ndarray,
    diversity: dict[str, np.ndarray],
    scores: np.ndarray,
    kept: dict[float, int],
) -> None:
    """Write map.png, diversity.png, look.png and scores.png to `out`."""
    cells, counts = np.unique(h3_cells, return_counts=True)
    edges = worldmap.log_edges(CAP, LEVELS)  # the bins of the cap: a cell past it shows in the last one
    worldmap.counts_map(
        cells,
        np.minimum(counts, CAP),
        out / "map.png",
        LEGENDS["map.png"],
        edges=edges,
        labels=worldmap.edge_labels(edges),
    )
    edges = quantile_bounds(diversity["diversity"], LEVELS)
    worldmap.counts_map(
        diversity["h3_cell"],
        diversity["diversity"],
        out / "diversity.png",
        LEGENDS["diversity.png"],
        edges=edges,
        labels=range_labels(edges),
    )
    rgb = unit_range(np.column_stack([diversity[f"pc{i}"] for i in (1, 2, 3)]))
    worldmap.rgb_map(diversity["h3_cell"], rgb, out / "look.png", LEGENDS["look.png"])
    draw_scores(scores, kept, out / "scores.png")


# --- Inputs ----------------------------------------------------------------------


def read_inputs(
    root: str, filesystem: HfFileSystem | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[float, int]]:
    """The inputs of the four figures, under `root`.

    `h3_cell` of every photo of data/all, the diversity table, the score histogram and the photos each
    threshold config keeps.
    """
    photos = ds.dataset(f"{root}/data/all", format="parquet", filesystem=filesystem)
    table = photos.to_table(columns=["h3_cell", "score_contrast"])
    h3_cells = table["h3_cell"].drop_null().to_numpy()
    scores = score_histogram(chunk.to_numpy() for chunk in table["score_contrast"].drop_null().chunks)
    kept = {
        t: ds.dataset(f"{root}/data/{config(t)}", format="parquet", filesystem=filesystem).count_rows()
        for t in THRESHOLDS
    }
    diversity_table = pq.read_table(f"{root}/state/diversity.parquet", filesystem=filesystem)
    diversity = {name: diversity_table[name].to_numpy() for name in diversity_table.column_names}
    return h3_cells, diversity, scores, kept


def main() -> None:
    """Draw the maps from the Hub, or from a local copy of the dataset."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="folder for the four figures")
    parser.add_argument("--revision", default="main", help="revision of the dataset on the Hub")
    parser.add_argument("--local", help="a local copy of the dataset instead of the Hub")
    args = parser.parse_args()
    if args.local:
        inputs = read_inputs(args.local)
    else:
        inputs = read_inputs(f"datasets/{REPO}@{args.revision}", HfFileSystem())
    draw(args.out, *inputs)


if __name__ == "__main__":
    main()
