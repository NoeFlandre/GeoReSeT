# /// script
# requires-python = ">=3.11"
# dependencies = ["georeset-common[maps]", "huggingface_hub>=0.34", "pyarrow>=21"]
#
# [tool.uv.sources]
# georeset-common = { path = "../..", editable = true }
# ///
"""The three maps of the iNaturalist Landscape Filtering card, drawn on H3 cells of resolution 5.

Resolution 5 (about 250 km²) is the resolution of the dataset's `h3_cell`, of its cap of 1,000
photos per cell and of `state/diversity.parquet`, so each map shows the values as computed, with
no second averaging. All three cover all photos of the `all` config, not a threshold subset.

- map.png: photos per cell, from `h3_cell` of `data/all`.
- diversity.png: `diversity` of `state/diversity.parquet` (mean cosine distance between the
  SigLIP2 embeddings of 50 photos of the cell; cells with fewer than 20 photos have no value).
- look.png: `pc1`-`pc3` of `state/diversity.parquet` as red, green and blue.
The maps have the look of every GeoReSeT map (`georeset_common.worldmap`): land with no value is light grey.

Run:  uv run --script maps.py OUTPUT_DIR [--revision REV]
Reads only the columns it needs from NoeFlandre/inat-landscape-filtering on the Hub.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from georeset_common import worldmap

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


def draw(out: Path, h3_cells: np.ndarray, diversity: dict[str, np.ndarray]) -> None:
    """Write map.png, diversity.png and look.png to `out`."""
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


# --- Inputs ----------------------------------------------------------------------


def read_inputs(
    root: str, filesystem: HfFileSystem | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """`h3_cell` of every photo of data/all and the diversity table, under `root`."""
    photos = ds.dataset(f"{root}/data/all", format="parquet", filesystem=filesystem)
    h3_cells = photos.to_table(columns=["h3_cell"])["h3_cell"].drop_null().to_numpy()
    table = pq.read_table(f"{root}/state/diversity.parquet", filesystem=filesystem)
    diversity = {name: table[name].to_numpy() for name in table.column_names}
    return h3_cells, diversity


def main() -> None:
    """Draw the maps from the Hub, or from a local copy of the dataset."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="folder for map.png, diversity.png and look.png")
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
