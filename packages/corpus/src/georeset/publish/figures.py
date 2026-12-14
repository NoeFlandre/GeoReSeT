"""Matplotlib rendering of the card's bar charts, in the colours of the maps (``georeset_common.worldmap``).

Excluded from mutation testing; the figures are checked by looking at them.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from georeset_common.worldmap import BLUE as BAR
from georeset_common.worldmap import SURFACE, TEXT_SECONDARY
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from georeset.normalize.languages import display_name

TEXT = "#0b0b0b"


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
