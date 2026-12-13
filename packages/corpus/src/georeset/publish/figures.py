"""Matplotlib rendering of the card figures, on the Equal Earth projection. Styling only: logic in ``geo``.

Excluded from mutation testing; the figures are checked by looking at them.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import itertools
import textwrap
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from georeset_common.world import LATITUDES, cell_rings, equal_earth
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter

from georeset.normalize.languages import display_name
from georeset.publish.geo import CELL_RESOLUTION, edge_labels, log_edges, outline

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
EMPTY = "#e3e2de"  # cells with data in the full dataset only, or land without enough
BAR = "#2a78d6"
# One-hue sequential ramp (light -> dark), resampled to the number of bins.
RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d2b5e"]
# Two-sided ramp for principal component scores: blue below zero, orange above.
DIVERGING = ["#0d2b5e", "#2a78d6", "#b7d3f6", "#f2f1ed", "#f6c9a8", "#d9702a", "#7a3410"]
LEVELS = 11
CAPTION_WIDTH = 100  # characters per line of a caption or bar label: the text stays within the map's width


MAP_DPI = 400  # a resolution-5 cell stays a few pixels wide on a world map


def _figure(width: float, height: float, dpi: int = 200) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def _cells(
    ax: Axes,
    cells: np.ndarray,
    values: np.ndarray | None = None,
    colours: np.ndarray | None = None,
    **kwargs: Any,
) -> PolyCollection:
    """``cells`` as their projected outlines, coloured by ``values`` (``cmap``, ``norm``) or ``colours``."""
    rings, owners = cell_rings(cells)
    drawn = PolyCollection(rings, linewidths=0.1, **kwargs)
    if colours is None:
        drawn.set_array(np.asarray(values)[owners])
        drawn.set_edgecolor("face")
    else:
        drawn.set_facecolor(np.asarray(colours)[owners])
        drawn.set_edgecolor(np.asarray(colours)[owners])
    drawn.set_clip_path(Polygon(outline(), transform=ax.transData))
    ax.add_collection(drawn)
    return drawn


def _grey(ax: Axes, cells: np.ndarray) -> None:
    """``cells`` in light grey, under the data."""
    _cells(ax, cells, colours=np.tile(to_rgba(EMPTY), (len(cells), 1)))


def _colour(hexes: PolyCollection) -> list[int]:
    """Bin the cells' means on log-spaced edges; return the edges."""
    values = cast("np.ndarray", hexes.get_array())  # _cells always sets the array when it colours by value
    edges = log_edges(float(values.max()) if values.size else 1, LEVELS)
    bins = len(edges) - 1
    hexes.set_cmap(ListedColormap(LinearSegmentedColormap.from_list("ramp", RAMP)(np.linspace(0, 1, bins))))
    hexes.set_norm(BoundaryNorm(edges, bins))
    return edges


def _colorbar(fig: Figure, ax: Axes, hexes: PolyCollection, edges: list[int], label: str) -> None:
    bar = _bar(fig, ax, hexes, label)
    bar.set_ticks([(lo + hi) / 2 for lo, hi in itertools.pairwise(edges)], labels=edge_labels(edges))


def _wrapped(text: str) -> str:
    """``text`` with each of its lines wrapped to ``CAPTION_WIDTH``."""
    return "\n".join(textwrap.fill(line, CAPTION_WIDTH) for line in text.split("\n"))


def _bar(fig: Figure, ax: Axes, hexes: PolyCollection, label: str, **kwargs: Any) -> Colorbar:
    """A horizontal colour bar under the map, in the card's quiet style."""
    bar = fig.colorbar(hexes, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40, **kwargs)
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    bar.outline.set_visible(False)
    bar.set_label(_wrapped(label), color=TEXT_SECONDARY, fontsize=9)
    return bar


def world_map(
    cells: np.ndarray,
    values: np.ndarray,
    path: Path,
    unit: str,
    grey: np.ndarray | None = None,
    *,
    resolution: int = CELL_RESOLUTION,
) -> Path:
    """``values`` per H3 cell (of ``resolution``, which the label names), log-binned on one blue ramp.

    ``grey``: cells drawn grey under them (the full dataset).
    """
    fig, ax = _figure(12, 6.4, MAP_DPI)
    label = f"{unit} per H3 cell (resolution {resolution})"
    if grey is not None:
        _grey(ax, grey)
        label += " (grey: the full dataset)"
    drawn = _cells(ax, cells, values)
    _world(ax)
    _colorbar(fig, ax, drawn, _colour(drawn), label)
    return _save(fig, path)


def _world(ax: Axes) -> None:
    """Equal Earth extent over the maps' latitudes, no axes."""
    x = outline()[:, 0]
    _, y = equal_earth(np.zeros(2), np.array(LATITUDES))
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(*y)
    ax.set_aspect("equal")
    ax.axis("off")


def rgb_map(cells: np.ndarray, rgb: np.ndarray, path: Path, land: np.ndarray, caption: str) -> Path:
    """``cells`` coloured by ``rgb`` (three values in [0, 1] each), over grey ``land``."""
    fig, ax = _figure(12, 6.4, MAP_DPI)
    _grey(ax, land)
    _cells(ax, cells, colours=np.asarray(rgb))
    _world(ax)
    fig.text(0.5, 0.06, _wrapped(caption), ha="center", va="top", color=TEXT_SECONDARY, fontsize=9)
    return _save(fig, path)


def diverging_map(
    cells: np.ndarray, values: np.ndarray, limit: float, label: str, path: Path, *, land: np.ndarray
) -> Path:
    """``cells`` coloured by ``values`` on a two-sided ramp from ``-limit`` to ``limit``, clipped beyond."""
    fig, ax = _figure(12, 6.4, MAP_DPI)
    _grey(ax, land)
    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    drawn = _cells(ax, cells, values, cmap=cmap, norm=Normalize(-limit, limit))
    _world(ax)
    _bar(fig, ax, drawn, label, extend="both")
    return _save(fig, path)


MILLION = 1_000_000
THOUSAND = 1_000


def language_bars(top: pl.DataFrame, path: Path) -> Path:
    """Horizontal bars of sentences per language label (language + script), largest on top."""
    fig, ax = _figure(8, 0.32 * top.height + 1.1)
    labels = [display_name(c) for c in top["language"]][::-1]
    values = top["sentences"].to_list()[::-1]
    ax.barh(labels, values, color=BAR, height=0.7)
    for y, value in enumerate(values):
        ax.text(value, y, f" {value:,}", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title(
        f"Sentences per language label (language + script), top {top.height}",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    ax.set_xlabel("sentences", fontsize=8, color=TEXT_SECONDARY)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x / MILLION:g}M" if x >= MILLION else f"{x:,.0f}")
    )
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=7)
    ax.tick_params(axis="y", colors=TEXT, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.set_xlim(0, max(values) * 1.18)
    return _save(fig, path)


AREA_TICKS = {
    1.0: "1 m²",
    1e2: "100 m²",
    1e4: "1 ha",
    1e6: "1 km²",
    1e8: "100 km²",
    1e10: "10,000 km²",
    1e12: "1M km²",
    1e14: "100M km²",
}


def _thousands(y: float, _: object) -> str:
    return f"{y / THOUSAND:g}k" if y >= THOUSAND else f"{y:,.0f}"


def area_histogram(bins: pl.DataFrame, median_m2: float, path: Path) -> Path:
    """Polygons per bin of area, on a log axis of area, with the median marked."""
    fig, ax = _figure(8, 3.2)
    lower, upper = bins["lower_m2"].to_numpy(), bins["upper_m2"].to_numpy()
    ax.bar(lower, bins["polygons"].to_numpy(), width=upper - lower, align="edge", color=BAR, linewidth=0)
    ax.set_xscale("log")
    ticks = [t for t in AREA_TICKS if lower[0] <= t <= upper[-1]]
    ax.set_xticks(ticks, [AREA_TICKS[t] for t in ticks])
    ax.minorticks_off()
    ax.axvline(median_m2, color=TEXT, linewidth=1, linestyle="--")
    ax.text(median_m2, ax.get_ylim()[1], " median", va="top", fontsize=8, color=TEXT)
    ax.set_title(
        f"Polygons with text per area, {int(bins['polygons'].sum()):,} polygons",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    ax.set_xlabel("area (log scale)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylabel("polygons", fontsize=8, color=TEXT_SECONDARY)
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(TEXT_SECONDARY)
    return _save(fig, path)
