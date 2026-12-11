"""Figures of the text quality audit, in the dark style shared with the maps.

Each figure makes one point. Medians are dots on their interquartile ranges, one
row per source, platform or language, so every label can be read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, cast

import polars as pl
from matplotlib.figure import Figure

from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.worldmap import AMBER, BACKGROUND, COAST, MAGENTA, TEXT

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from matplotlib.axes import Axes

DPI = 150
TOP_LANGUAGES = 8
FONT = 13
TITLE_FONT = 16
GEMMA, LFM = CAPTIONERS["gemma4"][0], CAPTIONERS["lfm3_vl"][0]


class _Series(NamedTuple):
    name: str
    colour: str
    medians: list[float]
    lower: list[float]
    upper: list[float]


def _groups(summary: pl.DataFrame, dataset: str, dimension: str, metric: str) -> pl.DataFrame:
    """Return one row per group with its count, median and quartiles."""
    return summary.filter(
        (pl.col("dataset") == dataset)
        & (pl.col("dimension") == dimension)
        & (pl.col("metric") == metric)
        & pl.col("median").is_not_null()
    ).select("group", "n", "median", "q25", "q75")


def _by_median(groups: pl.DataFrame) -> pl.DataFrame:
    return groups.sort("median", descending=True)


def _by_group(groups: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["group"]: row for row in groups.iter_rows(named=True)}


def _figure(title: str, width: float = 12.0) -> Figure:
    figure = Figure(figsize=(width, 6.0), dpi=DPI, facecolor=BACKGROUND)
    figure.suptitle(title, color=TEXT, fontsize=TITLE_FONT)
    return figure


def _style(axes: Axes, xlabel: str) -> None:
    axes.set_facecolor(BACKGROUND)
    axes.tick_params(colors=TEXT, labelsize=FONT)
    axes.set_xlabel(xlabel, color=TEXT, fontsize=FONT)
    for spine in axes.spines.values():
        spine.set_color(COAST)
    axes.grid(axis="x", color=COAST, linewidth=0.8)
    axes.set_axisbelow(True)


def _dots(axes: Axes, labels: Sequence[str], series: Sequence[_Series], xlabel: str) -> None:
    """Draw each series as a median dot on its interquartile range, per label."""
    for index, item in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * 0.3
        rows = [position + offset for position in range(len(labels))]
        axes.hlines(rows, item.lower, item.upper, colors=item.colour, linewidth=3, alpha=0.5)
        axes.scatter(item.medians, rows, color=item.colour, s=90, zorder=3, label=item.name)
    axes.set_yticks(range(len(labels)), labels=labels)
    axes.invert_yaxis()
    _style(axes, xlabel)
    if len(series) > 1:
        axes.legend(facecolor=BACKGROUND, edgecolor=COAST, labelcolor=TEXT, fontsize=FONT)


def _single(frame: pl.DataFrame, name: str, colour: str) -> tuple[list[str], _Series]:
    labels = frame["group"].to_list()
    return cast("list[str]", labels), _Series(  # pragma: no mutate (types only)
        name,
        colour,
        frame["median"].to_list(),
        frame["q25"].to_list(),
        frame["q75"].to_list(),
    )


def corpus_length(summary: pl.DataFrame) -> Figure:
    """Words per text by corpus source: the corpus texts are short."""
    frame = _by_median(_groups(summary, "corpus", "source", "words"))
    low, high = frame["median"].min(), frame["median"].max()
    figure = _figure(f"Corpus texts are short: medians run from {low:.0f} to {high:.0f} words by source")
    labels = [f"{row['group']} ({row['n']:,} texts)" for row in frame.iter_rows(named=True)]
    _, series = _single(frame, "words", AMBER)
    _dots(
        figure.add_subplot(),
        labels,
        [series],
        "Words per text: median and interquartile range",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return figure


def corpus_language_confidence(summary: pl.DataFrame) -> Figure:
    """GlotLID confidence by corpus source, and for the most frequent languages."""
    metric = "language_confidence"
    by_source = _by_median(_groups(summary, "corpus", "source", metric))
    by_language = _by_median(
        _groups(summary, "corpus", "language", metric).sort("n", descending=True).head(TOP_LANGUAGES)
    )
    low, high = by_source["median"].min(), by_source["median"].max()
    figure = _figure(
        f"GlotLID confidence runs from {low:.2f} to {high:.2f} across corpus sources",
        width=14.0,
    )
    source_axes = figure.add_subplot(1, 2, 1)
    language_axes = figure.add_subplot(1, 2, 2)
    source_labels, source_series = _single(by_source, "source", AMBER)
    _dots(
        source_axes,
        source_labels,
        [source_series],
        "GlotLID confidence: median and interquartile range",
    )
    source_axes.set_title("By source", color=TEXT, fontsize=FONT + 1)
    language_labels, language_series = _single(by_language, "language", MAGENTA)
    _dots(
        language_axes,
        language_labels,
        [language_series],
        "GlotLID confidence: median and interquartile range",
    )
    language_axes.set_title("By top language", color=TEXT, fontsize=FONT + 1)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return figure


def _captions_figure(summary: pl.DataFrame, metric: str, phrase: str, width: float = 12.0) -> Figure:
    """Compare the two captioners' medians on each platform, one row per platform."""
    gemma = _by_group(_groups(summary, "captions-gemma4", "source", metric))
    lfm = _by_group(_groups(summary, "captions-lfm3_vl", "source", metric))
    platforms = sorted(gemma.keys() & lfm.keys(), key=lambda p: -gemma[p]["median"])
    wins = sum(lfm[p]["median"] > gemma[p]["median"] for p in platforms)
    figure = _figure(
        f"{LFM} captions {phrase} {GEMMA} captions on {wins} of {len(platforms)} platforms",
        width=width,
    )

    def series(name: str, colour: str, rows: dict[str, dict[str, Any]]) -> _Series:
        picked = [rows[p] for p in platforms]
        return _Series(
            name,
            colour,
            [row["median"] for row in picked],
            [row["q25"] for row in picked],
            [row["q75"] for row in picked],
        )

    _dots(
        figure.add_subplot(),
        platforms,
        [series(GEMMA, AMBER, gemma), series(LFM, MAGENTA, lfm)],
        "Median and interquartile range per caption",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return figure


def captions_length(summary: pl.DataFrame) -> Figure:
    """Words per caption, by platform, for the two captioners."""
    return _captions_figure(summary, "words", "are longer than")


def captions_lexical_diversity(summary: pl.DataFrame) -> Figure:
    """MTLD of the captions, by platform, for the two captioners."""
    return _captions_figure(summary, "mtld", "are more lexically varied than")


_BUILDERS: tuple[tuple[str, Callable[[pl.DataFrame], Figure]], ...] = (
    ("corpus_length.png", corpus_length),
    ("corpus_language_confidence.png", corpus_language_confidence),
    ("captions_length.png", captions_length),
    ("captions_lexical_diversity.png", captions_lexical_diversity),
)
FIGURES = tuple(name for name, _ in _BUILDERS)


def render_figures(summary: pl.DataFrame, out_dir: Path) -> list[Path]:
    """Write the four figures of the audit into ``out_dir`` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, build in _BUILDERS:
        path = out_dir / name
        build(summary).savefig(path, facecolor=BACKGROUND, bbox_inches="tight")
        paths.append(path)
    return paths
