"""Summary table of the text quality audit, and its section of the dataset card."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.card import exhibit
from georeset_corpus_assessment.publish import QUALITY_FIGURES
from georeset_corpus_assessment.quality import METRICS
from georeset_corpus_assessment.quality_figures import FIGURES, render_figures

if TYPE_CHECKING:
    from pathlib import Path

DIMENSIONS = ("source", "language")
_CARD_COLUMNS = (
    ("words", "Words", "{:.0f}"),
    ("sentences", "Sentences", "{:.0f}"),
    ("mtld", "MTLD", "{:.0f}"),
    ("duplicate_trigram_fraction", "Repeated 3-grams", "{:.3f}"),
    ("language_confidence", "Language confidence", "{:.3f}"),
)
_INTRO = (
    "Reference-free checks of the texts themselves, on up to 3,000 texts per source "
    "and language: word and sentence counts, MTLD, the share of characters in "
    "repeated word 3-grams, and the GlotLID confidence of the labelled language. "
    "The table gives medians by dataset and source. The full summary is in "
    "[`quality/summary.csv`](quality/summary.csv)."
)
_FIGURES_NOTE = (
    "Each figure makes one point. The captions are all English, and their GlotLID "
    "confidence is near 1.0 on every platform, so the language figure covers the "
    "corpus only."
)
_TABLE_CAPTION = (
    "one row per dataset and source; 'Texts' counts the texts checked, the other columns are medians: "
    "words and sentences per text, MTLD (higher is more varied), the share of characters in repeated "
    "word 3-grams (0 to 1) and the GlotLID confidence (0 to 1)."
)
# Each figure's intro and caption, by file name.
_FIGURE_LEGENDS = {
    "corpus_length.png": (
        "How long the corpus texts are, per source:",
        "median words per text, with the interquartile range, per corpus source.",
    ),
    "corpus_language_confidence.png": (
        "How sure GlotLID is of each corpus text's labelled language:",
        "median GlotLID confidence (0 to 1), with the interquartile range, by source and by top language.",
    ),
    "captions_length.png": (
        "How long the two captioners' captions are, per platform:",
        "median words per caption, with the interquartile range, per photo platform and captioner.",
    ),
    "captions_lexical_diversity.png": (
        "How varied the two captioners' words are, per platform:",
        (
            "median MTLD per caption (higher is more varied), with the interquartile range, per platform "
            "and captioner."
        ),
    ),
}


def summarise(scores: pl.DataFrame, dimension: str) -> pl.DataFrame:
    """Return the count, median and quartiles of each metric per dataset and group.

    ``dimension`` is ``source`` or ``language``. Missing values are left out of
    each statistic. The table is long: one row per dataset, group and metric.
    """
    return pl.concat([_summarise_metric(scores, dimension, m) for m in METRICS])


def _summarise_metric(
    scores: pl.DataFrame,
    dimension: str,
    metric: str,
) -> pl.DataFrame:
    values = pl.col(metric)
    return (
        scores.group_by("dataset", dimension)
        .agg(
            values.drop_nulls().count().alias("n"),
            values.median().alias("median"),
            values.quantile(0.25, interpolation="linear").alias("q25"),
            values.quantile(0.75, interpolation="linear").alias("q75"),
        )
        .rename({dimension: "group"})
        .with_columns(
            pl.lit(dimension).alias("dimension"),
            pl.lit(metric).alias("metric"),
        )
        .select("dataset", "dimension", "group", "metric", "n", "median", "q25", "q75")
        .sort("dataset", "group")
    )


def write_report(scores: pl.DataFrame, out_dir: Path) -> list[Path]:
    """Write ``summary.csv`` (by source and by language) and the four figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pl.concat([summarise(scores, dimension) for dimension in DIMENSIONS])
    summary_path = out_dir / "summary.csv"
    summary.write_csv(summary_path)
    return [summary_path, *render_figures(summary, out_dir)]


def _table(summary: pl.DataFrame) -> str:
    """Return the markdown table: one row per dataset and source, medians per metric."""
    sources = summary.filter(pl.col("dimension") == "source")
    medians = {
        (row["dataset"], row["group"], row["metric"]): row["median"] for row in sources.iter_rows(named=True)
    }
    header = ["Dataset", "Source", "Texts", *(label for _, label, _ in _CARD_COLUMNS)]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * 2 + "---:|" * (len(header) - 2),
    ]
    counts = sources.filter(pl.col("metric") == "language_confidence").sort(["dataset", "group"])
    for row in counts.iter_rows(named=True):
        dataset, source = row["dataset"], row["group"]
        values = [
            dataset,
            source,
            f"{row['n']:,}",
            *(fmt.format(medians[(dataset, source, metric)]) for metric, _, fmt in _CARD_COLUMNS),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def quality_section(summary: pl.DataFrame) -> str:
    """Return the card section of the text quality audit, from its summary table."""
    figures = [
        exhibit(
            _FIGURE_LEGENDS[name][0],
            f"![{name.removesuffix('.png').replace('_', ' ').capitalize()}]({QUALITY_FIGURES}{name})",
            _FIGURE_LEGENDS[name][1],
        )
        for name in FIGURES
    ]
    parts = ["## Text quality", exhibit(_INTRO, _table(summary), _TABLE_CAPTION), *figures, _FIGURES_NOTE]
    return "\n\n".join(parts) + "\n\n"
