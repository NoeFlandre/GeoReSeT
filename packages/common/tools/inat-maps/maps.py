# /// script
# requires-python = ">=3.11"
# dependencies = ["h3>=4.1", "huggingface_hub>=0.34", "matplotlib>=3.9", "numpy>=2", "pyarrow>=21"]
# ///
"""The three maps of the iNaturalist Landscape Filtering card, drawn on H3 cells of resolution 5.

Resolution 5 (about 250 km²) is the resolution of the dataset's `h3_cell`, of its cap of 1,000
photos per cell and of `state/diversity.parquet`, so each map shows the values as computed, with
no second averaging. All three cover all photos of the `all` config, not a threshold subset.

- map.png: photos per cell, from `h3_cell` of `data/all`.
- diversity.png: `diversity` of `state/diversity.parquet` (mean cosine distance between the
  SigLIP2 embeddings of 50 photos of the cell; cells with fewer than 20 photos have no value).
- look.png: `pc1`-`pc3` of `state/diversity.parquet` as red, green and blue.
Land cells with no value (`state/land-grid.parquet`) are light grey; the sea is white.

Run:  uv run --script maps.py OUTPUT_DIR [--revision REV]
Reads only the columns it needs from NoeFlandre/inat-landscape-filtering on the Hub.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from h3.api import basic_int as h3
from huggingface_hub import HfFileSystem
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Polygon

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

BG, MUTED, LAND_GREY = "#fbfbf9", "#5b6670", "#e8e8e6"
GREENS = ("#e4eed9", "#b9d59c", "#86b766", "#5a9640", "#3a7429", "#22531a", "#123510")
BLUES = ("#b9d3f5", "#86b4ef", "#5596e6", "#2b78d6", "#1c5aa8", "#11407e", "#0b2f61")
SIZE, DPI = (16, 8.6), 400
HALF_TURN, TURN = 180.0, 360.0

mpl.rcParams.update(
    {"font.family": ["Inter", "DejaVu Sans"], "figure.facecolor": BG, "savefig.facecolor": BG}
)


# --- Bins and colours ----------------------------------------------------------


def count_bounds(cap: int, bins: int = 12) -> list[int]:
    """Log-spaced bin edges from 1 to the cap (the last edge is cap + 1)."""
    return sorted({round(v) for v in np.geomspace(1, cap + 1, bins)})


def count_labels(bounds: list[int]) -> list[str]:
    """One label per bin: its first and last count."""
    return [f"{lo:,}" if hi - lo == 1 else f"{lo:,}-{hi - 1:,}" for lo, hi in pairwise(bounds)]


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


def ramp(colors: tuple[str, ...], n: int) -> ListedColormap:
    """`n` colours evenly spaced along `colors`."""
    return ListedColormap(LinearSegmentedColormap.from_list("ramp", colors)(np.linspace(0, 1, n)))


# --- Geometry --------------------------------------------------------------------

_A1, _A2, _A3, _A4, _M = 1.340264, -0.081106, 0.000893, 0.003796, np.sqrt(3) / 2


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth projection (Šavrič, Patterson and Jenny, 2018), which keeps areas."""
    lam, theta = np.radians(lon), np.arcsin(_M * np.sin(np.radians(lat)))
    t2 = theta**2
    t6 = t2**3
    x = lam * np.cos(theta) / (_M * (_A1 + 3 * _A2 * t2 + t6 * (7 * _A3 + 9 * _A4 * t2)))
    return x, theta * (_A1 + _A2 * t2 + t6 * (_A3 + _A4 * t2))


_LATS = np.linspace(-60, 84, 145)  # the maps leave out Antarctica
FRAME = np.column_stack(
    equal_earth(np.repeat([-HALF_TURN, HALF_TURN], len(_LATS)), np.concatenate([_LATS, _LATS[::-1]]))
)


def sides(ring: np.ndarray) -> list[np.ndarray]:
    """The (lon, lat) ring with continuous longitudes, twice if it crosses 180°: once on each side."""
    step = ring[:, 0] - ring[0, 0]
    lon = ring[:, 0] - TURN * (step > HALF_TURN) + TURN * (step < -HALF_TURN)
    ring = np.column_stack([lon, ring[:, 1]])
    if lon.min() >= -HALF_TURN and lon.max() <= HALF_TURN:
        return [ring]
    return [ring, ring + np.array([TURN if lon.min() < -HALF_TURN else -TURN, 0.0])]


def polygons(cells: np.ndarray) -> tuple[PolyCollection, np.ndarray]:
    """The projected outlines of the cells, and the index of the cell of each outline."""
    rings, owner = [], []
    for i, cell in enumerate(cells):
        for side in sides(np.array(h3.cell_to_boundary(int(cell)), dtype=float)[:, ::-1]):
            rings.append(np.column_stack(equal_earth(side[:, 0], side[:, 1])))
            owner.append(i)
    return PolyCollection(rings, edgecolors="face", linewidths=0.1), np.array(owner, int)


# --- Drawing ---------------------------------------------------------------------


def world(
    cells: np.ndarray, values: np.ndarray, land: np.ndarray
) -> tuple[plt.Figure, plt.Axes, PolyCollection]:
    """A map of the cells with their values (numbers or RGB rows), over grey land cells."""
    fig, ax = plt.subplots(figsize=SIZE)
    frame = Polygon(FRAME, transform=ax.transData)
    grey, _ = polygons(np.setdiff1d(land, cells))
    grey.set(facecolor=LAND_GREY, zorder=0)
    shapes, owner = polygons(cells)
    picked = values[owner]
    if picked.ndim > 1:  # RGB rows
        shapes.set_facecolor(picked)
    else:
        shapes.set_array(picked)
    for layer in (grey, shapes):
        ax.add_collection(layer, autolim=False)
        layer.set_clip_path(frame)
    x, y = FRAME[:, 0], FRAME[:, 1]
    ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()), aspect="equal")
    ax.axis("off")
    return fig, ax, shapes


def binned(
    path: Path,
    cells: np.ndarray,
    values: np.ndarray,
    *,
    land: np.ndarray,
    bounds: list[float],
    labels: list[str],
    colors: tuple[str, ...],
) -> None:
    """Write a map of `values` in the bins of `bounds`, with a legend bar."""
    fig, ax, shapes = world(cells, np.asarray(values, float), land)
    shapes.set(cmap=ramp(colors, len(bounds) - 1), norm=BoundaryNorm(bounds, len(bounds) - 1))
    bar = fig.colorbar(
        shapes,
        ax=ax,
        orientation="horizontal",
        fraction=0.04,
        pad=0.02,
        aspect=45,
        ticks=[(lo + hi) / 2 for lo, hi in pairwise(bounds)],
    )
    bar.ax.set_xticklabels(labels)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=11, colors=MUTED)
    bar.set_label(LEGENDS[path.name], fontsize=13, color=MUTED)
    save(fig, path)


def save(fig: plt.Figure, path: Path) -> None:
    """Write the figure as a PNG and free it."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def draw(out: Path, h3_cells: np.ndarray, diversity: dict[str, np.ndarray], land: np.ndarray) -> None:
    """Write map.png, diversity.png and look.png to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    cells, counts = np.unique(h3_cells, return_counts=True)
    bounds = count_bounds(CAP)
    labels = count_labels(bounds)
    binned(out / "map.png", cells, counts, land=land, bounds=bounds, labels=labels, colors=BLUES)
    edges = quantile_bounds(diversity["diversity"], 10)
    binned(
        out / "diversity.png",
        diversity["h3_cell"],
        diversity["diversity"],
        land=land,
        bounds=edges,
        labels=range_labels(edges),
        colors=GREENS,
    )
    rgb = unit_range(np.column_stack([diversity[f"pc{i}"] for i in (1, 2, 3)]))
    fig, ax, _ = world(diversity["h3_cell"], rgb, land)
    legend = LEGENDS["look.png"]
    ax.text(0.5, -0.02, legend, transform=ax.transAxes, ha="center", va="top", fontsize=13, color=MUTED)
    save(fig, out / "look.png")


# --- Inputs ----------------------------------------------------------------------


def read_inputs(
    root: str, filesystem: HfFileSystem | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """`h3_cell` of every photo of data/all, the diversity table and the land cells, under `root`."""
    photos = ds.dataset(f"{root}/data/all", format="parquet", filesystem=filesystem)
    h3_cells = photos.to_table(columns=["h3_cell"])["h3_cell"].drop_null().to_numpy()
    table = pq.read_table(f"{root}/state/diversity.parquet", filesystem=filesystem)
    diversity = {name: table[name].to_numpy() for name in table.column_names}
    land = pq.read_table(f"{root}/state/land-grid.parquet", filesystem=filesystem)["h3_cell"].to_numpy()
    return h3_cells, diversity, land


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
