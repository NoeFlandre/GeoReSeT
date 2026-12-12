"""The charts of the landscape-score ablation, in the dark style shared with the maps.

Both read the ``analyses/landscape/`` tables of the photo pools, per tenth of each sample
from the lowest landscape scores to the highest, at level 1:

- ``assets/landscape.png``: the language model's micro F1 (top row) and macro F1
  (bottom row) per eval, one line per captioner with its 95% interval as a band,
  beside the baseline that gives every photo of a tenth its most frequent true
  class.
- ``assets/landscape_classes.png``: the F1 of each of the eval's most frequent true
  classes, one panel per eval and captioner, so a class can be followed across the
  tenths with the class mix held out.

Every line is named at its end; a class keeps its colour in every panel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from matplotlib.figure import Figure

from georeset_corpus_assessment.comparison import (
    eval_changes,
    landscape_evals,
    short_heading,
)
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES_FIGURE,
    LANDSCAPE_FIGURE,
    MAJORITY,
    frequent_classes,
)
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.worldmap import AMBER, BACKGROUND, COAST, MAGENTA, TEXT

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from matplotlib.axes import Axes

    from georeset_corpus_assessment.comparison import LandscapeEval, Variant
    from georeset_corpus_assessment.landscape import Landscape

DPI = 150
FONT = 12
TITLE_FONT = 15
COLOURS = {"gemma4": AMBER, "lfm3_vl": MAGENTA}
BASELINE = "#8b93a5"
BAND_ALPHA = 0.18
MEASURES = (("micro_f1", "Micro F1, level 1"), ("macro_f1", "Macro F1, level 1"))
# The dark steps of the categorical palette, in their fixed order: one per class.
CLASS_COLOURS = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23")
# An end label is cut to this many characters.
LABEL_CHARACTERS = 26
# End labels closer than this share of the axis height are pushed apart.
LABEL_GAP = 0.06


def landscape_figure(pools: list[Variant]) -> Figure:
    """Draw micro and macro F1 per landscape-score tenth for every photo eval."""
    panels = landscape_evals(pools)
    figure = Figure(figsize=(7.5 * len(panels), 10.0), dpi=DPI, facecolor=BACKGROUND)
    figure.suptitle(_title(panels), color=TEXT, fontsize=TITLE_FONT)
    grid = figure.subplots(2, len(panels), squeeze=False, sharey="row")
    for column, panel in enumerate(panels):
        for row, measure in enumerate(MEASURES):
            _draw_scores(grid[row][column], panel, measure, (row, column))
    _label_ends(grid.flat)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def _draw_scores(
    axes: Axes,
    panel: LandscapeEval,
    measure: tuple[str, str],
    at: tuple[int, int],
) -> None:
    """Draw one eval's captioners and baseline for one measure; title the edges."""
    heading, members = panel
    column, label = measure
    for pool, tables in members:
        _line(axes, _tenths(tables, "model"), column, _captioned(pool))
    baseline = _tenths(members[0][1], MAJORITY)
    _line(axes, baseline, column, ("Majority class", BASELINE), band=False)
    row, place = at
    _style(axes, heading if row == 0 else "", label if place == 0 else "")


def classes_figure(pools: list[Variant]) -> Figure:
    """Draw each frequent class's F1 per tenth: one row per eval, one panel per pool."""
    panels = landscape_evals(pools)
    columns = max(len(members) for _, members in panels)
    figure = Figure(figsize=(7.5 * columns, 5.0 * len(panels)), dpi=DPI, facecolor=BACKGROUND)
    figure.suptitle(
        "F1 of each frequent true class per landscape-score tenth",
        color=TEXT,
        fontsize=TITLE_FONT,
    )
    grid = figure.subplots(len(panels), columns, squeeze=False, sharey=True)
    for row, panel in enumerate(panels):
        _draw_class_row(list(grid[row]), panel)
    _label_ends(axes for axes in grid.flat if axes.get_visible())
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def _draw_class_row(row: list[Axes], panel: LandscapeEval) -> None:
    """Draw one eval's pools side by side, a class in one colour; hide spare axes."""
    heading, members = panel
    followed = frequent_classes(members[0][1], len(CLASS_COLOURS))
    colours = dict(zip(followed, CLASS_COLOURS, strict=False))
    for column, (pool, tables) in enumerate(members):
        captioner = CAPTIONERS[pool.captioner][0]
        _draw_classes(row[column], tables, colours)
        title = f"{short_heading(heading)}, {captioner} captions"
        _style(row[column], title, "F1, level 1" if column == 0 else "")
    for axes in row[len(members) :]:
        axes.set_visible(False)


def render_landscape_figures(pools: list[Variant], out_dir: Path) -> list[Path]:
    """Write both charts at their dataset paths under ``out_dir``; return the paths."""
    paths = []
    for name, draw in (
        (LANDSCAPE_FIGURE, landscape_figure),
        (LANDSCAPE_CLASSES_FIGURE, classes_figure),
    ):
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        draw(pools).savefig(path, facecolor=BACKGROUND, bbox_inches="tight")
        paths.append(path)
    return paths


def _title(panels: list[LandscapeEval]) -> str:
    """Say how much micro F1 moves from the lowest tenth to the highest, per eval."""
    return (
        "From the lowest to the highest landscape tenth, language-model micro F1 "
        f"changes by {eval_changes(panels)}"
    )


def _tenths(tables: Landscape, method: str) -> pl.DataFrame:
    """Return one method's level-1 scores per tenth, lowest scores first."""
    return tables.scores.filter(
        pl.col("binning") == "decile",
        pl.col("level") == 1,
        pl.col("method") == method,
    ).sort("bin")


def _captioned(pool: Variant) -> tuple[str, str]:
    return f"{CAPTIONERS[pool.captioner][0]} captions", COLOURS[pool.captioner]


def _line(
    axes: Axes,
    tenths: pl.DataFrame,
    measure: str,
    named: tuple[str, str],
    *,
    band: bool = True,
) -> None:
    """Draw one series, solid with its interval, or dashed without one."""
    label, colour = named
    axes.plot(
        tenths["bin"],
        tenths[measure],
        "-" if band else "--",
        color=colour,
        linewidth=2,
        marker="o",
        markersize=4,
        label=label,
    )
    if band:
        axes.fill_between(
            tenths["bin"],
            tenths[f"{measure}_low"],
            tenths[f"{measure}_high"],
            color=colour,
            alpha=BAND_ALPHA,
            linewidth=0,
        )


def _draw_classes(axes: Axes, tables: Landscape, colours: dict[str, str]) -> None:
    classes = tables.classes.filter(pl.col("binning") == "decile", pl.col("level") == 1).sort("bin")
    for identifier, colour in colours.items():
        line = classes.filter(pl.col("identifier") == identifier)
        name = line["name"][0] if line.height else None
        axes.plot(
            line["bin"],
            line["f1"],
            color=colour,
            linewidth=2,
            marker="o",
            markersize=4,
            label=name or identifier,
        )


def _style(axes: Axes, title: str, ylabel: str) -> None:
    axes.set_title(title, color=TEXT, fontsize=FONT + 1)
    axes.set_facecolor(BACKGROUND)
    axes.tick_params(colors=TEXT, labelsize=FONT)
    axes.set_xticks(range(1, 11))
    axes.set_xlim(0.6, 10.4)
    axes.set_xlabel(
        "Tenth of the photos by landscape score (1 = lowest)",
        color=TEXT,
        fontsize=FONT,
    )
    axes.set_ylabel(ylabel, color=TEXT, fontsize=FONT)
    for spine in axes.spines.values():
        spine.set_color(COAST)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color=COAST, linewidth=0.8)
    axes.set_axisbelow(True)


def _label_ends(panels: Iterable[Axes]) -> None:
    """Name every line at its right end, pushing apart labels that would touch."""
    for axes in panels:
        low, high = axes.get_ylim()
        ends = _ends(axes)
        heights = _spread([value for value, _, _ in ends], LABEL_GAP * (high - low))
        for y, (_, label, colour) in zip(heights, ends, strict=True):
            axes.annotate(
                _short(label),
                xy=(axes.get_xlim()[1], y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=TEXT,
                fontsize=FONT - 2,
                annotation_clip=False,
                bbox={
                    "boxstyle": "square,pad=0.1",
                    "facecolor": colour,
                    "alpha": 0.25,
                    "linewidth": 0,
                },
            )


def _ends(axes: Axes) -> list[tuple[float, str, str]]:
    """Return each line's last value, label and colour, lowest first."""
    return sorted(
        (float(values[-1]), str(line.get_label()), str(line.get_color()))
        for line in axes.get_lines()
        if len(values := np.asarray(line.get_ydata(), dtype=float))
    )


def _spread(values: list[float], gap: float) -> list[float]:
    """Return sorted heights moved up just enough to sit ``gap`` apart."""
    placed: list[float] = []
    for value in values:
        placed.append(max(value, placed[-1] + gap) if placed else value)
    return placed


def _short(label: str) -> str:
    """Return the label up to its first colon, cut to ``LABEL_CHARACTERS``."""
    label = label.split(":", maxsplit=1)[0]
    if len(label) <= LABEL_CHARACTERS:
        return label
    return f"{label[: LABEL_CHARACTERS - 1].rstrip()}…"
