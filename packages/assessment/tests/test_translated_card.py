"""The root card's section on translated sentences and its splice into the card."""

import polars as pl
import pytest
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.comparison import Variant, splice_section
from georeset_corpus_assessment.configs import listing
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from georeset_corpus_assessment.translated_card import (
    splice,
    translation_section,
)
from support import knn_results, make_results, place_results

GEMMA = "gemma4-e4b-p2fb4856"


def make_run(legend: Legend, sentences: str, folder: str, labelling_round: str = GEMMA) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse="yes",
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=10,
        knn=knn_results(),
        places=place_results(),
        labelling_round=labelling_round,
        folder=f"{folder}/" if folder else "",
        sentences=sentences,
    )


@pytest.fixture
def runs(legend: Legend) -> list[Variant]:
    return [
        make_run(legend, "translated", "eunis/sentences/translated/gemma4"),
        make_run(legend, "matched", "eunis/sentences/matched/gemma4"),
        make_run(legend, "original", ""),
    ]


LANGUAGES = {
    "eunis/sentences/translated/gemma4": pl.DataFrame(
        {
            "language": ["deu_Latn", "deu_Latn", "fra_Latn"],
            "level": [1, 2, 1],
            "sentences": [1200, 1200, 30],
            "micro_f1": [0.5, 0.4, 0.25],
            "macro_f1": [0.2, 0.1, 0.125],
        }
    )
}


def test_section_compares_translated_matched_and_english_runs(
    runs: list[Variant],
) -> None:
    text = translation_section(runs, LANGUAGES)
    assert text.startswith("## Translated sentences\n")
    assert missing_legends(text) == []
    assert "### EUNIS habitats" in text
    assert "### WorldCover" not in text
    assert "Gemma 4 E4B-it, describes land use, translated |" in text
    assert "Gemma 4 E4B-it, describes land use, English in the translated cells |" in text
    assert "In short:** In the Gemma 4 E4B-it pool, translated sentences" in text
    assert "| `deu_Latn` | 0.500 / 0.200 (1,200 sentences) |" in text
    assert "| `fra_Latn` | 0.250 / 0.125 (30 sentences) |" in text


def test_language_table_marks_a_language_one_run_lacks(legend: Legend) -> None:
    lfm = make_run(legend, "translated", "eunis/sentences/translated/lfm25", settings.DEFAULT_ROUND)
    matched = make_run(legend, "matched", "eunis/sentences/matched/lfm25", settings.DEFAULT_ROUND)
    gemma = make_run(legend, "translated", "eunis/sentences/translated/gemma4")
    gemma_matched = make_run(legend, "matched", "eunis/sentences/matched/gemma4")
    languages = {
        **LANGUAGES,
        "eunis/sentences/translated/lfm25": LANGUAGES["eunis/sentences/translated/gemma4"].head(1),
    }
    text = translation_section([lfm, matched, gemma, gemma_matched], languages)
    assert "| Language | LFM2.5-2.6B | Gemma 4 E4B-it |" in text
    assert "| `fra_Latn` | n/a | 0.250 / 0.125 (30 sentences) |" in text
    assert "| `deu_Latn` | 0.500 / 0.200 (1,200 sentences) |" in text


CARD = """---
license: other
configs:
- config_name: a-predictions
  data_files: a/predictions.parquet
  default: true
- config_name: eunis-sentences-yes-lfm-predictions
  data_files: eunis/sentences/yes/lfm25/predictions.parquet
- config_name: eunis-sentences-translated-gemma-predictions
  data_files: eunis/sentences/translated/gemma4/predictions.parquet
tags:
- x
---

# Card

## Results

Scores.

## Limitations

Maps.
"""


def test_splice_adds_the_section_and_configs_drops_retired_ones_and_is_idempotent() -> None:
    lines = listing(["eunis/sentences/translated/gemma4/predictions.parquet"])
    section = "## Translated sentences\n\nNew.\n\n"
    once = splice(CARD, section, lines)
    assert "eunis-sentences-translated-gemma-predictions" not in once
    assert "eunis-sentences-yes-lfm-predictions" not in once  # a retired one-file config
    kept = "  data_files: a/predictions.parquet\n  default: true\n"
    assert f"{kept}- config_name: translated_predictions\n" in once
    assert "tags:\n- x\n---\n" in once
    assert "Scores.\n\n## Translated sentences\n\nNew.\n\n## Limitations\n" in once
    assert splice(once, section, lines) == once


def test_splice_section_needs_a_limitations_section() -> None:
    with pytest.raises(ValueError, match="Limitations"):
        splice_section("# Card\n", "## Translated sentences\n\nNew.\n\n")


def test_section_without_language_scores_has_no_language_table(
    runs: list[Variant],
) -> None:
    text = translation_section(runs, {})
    assert "per source language" not in text
