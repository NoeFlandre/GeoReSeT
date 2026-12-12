"""The root card tells what the evaluation measures: the land signal in a text, not a model's quality."""

from dataclasses import replace
from pathlib import Path

import polars as pl

from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.root_card import (
    SMALL_FILES,
    broken_links,
    hub_variant,
    orphan_figures,
    refresh_card,
)
from test_comparison import landscaped, make_variant
from test_root_card import write_folder


def gap_table(micro: tuple[float, float], macro: tuple[float, float]) -> pl.DataFrame:
    """A per-text location gap table, as ``location/gap.parquet`` holds it, at level 1."""
    rows = []
    for metric, (text, location) in (("micro_f1", micro), ("macro_f1", macro)):
        gap = text - location
        rows.append(
            {
                "level": 1,
                "metric": metric,
                "text_k": 5,
                "location_k": 5,
                "texts": 2,
                "text": text,
                "location": location,
                "gap": gap,
                "gap_low": gap - 0.01,
                "gap_high": gap + 0.01,
            }
        )
    return pl.DataFrame(rows)


def located(legend: Legend, micro: tuple[float, float] = (0.1, 0.06)) -> Variant:
    return replace(make_variant(legend, "yes", 10), location=gap_table(micro, (0.01, 0.02)))


def section(text: str, heading: str) -> str:
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_the_card_opens_with_the_signal_a_text_carries(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    lead = text.split("# GeoReSeT Corpus Assessment\n", 1)[1].split("\n## ", 1)[0]

    assert "Can a language model" not in text
    assert "signal" in lead
    for word in ("EUNIS", "WorldCover", "nearest neighbours", "language model", "location"):
        assert word in lead


def test_the_figure_intro_names_both_maps(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])

    assert "to the land-cover map at its place" not in text
    assert "the EUNIS habitat and the WorldCover land cover at its place:\n\n![" in text


def test_the_card_goes_from_summary_to_results_to_use_to_method(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    order = [
        "## Results",
        "## Using the data",
        "## Dataset structure",
        "## How the evaluation works",
        "## Detailed results",
        "## Limitations",
        "## License",
        "## Changelog",
        "## Citation",
    ]
    assert [text.index(f"\n{part}\n") for part in order] == sorted(
        text.index(f"\n{part}\n") for part in order
    )
    for old in ("## Quick start", "## How it works", "## More results"):
        assert old not in text


def test_the_headline_sets_the_text_against_the_majority_class_and_the_location(legend: Legend) -> None:
    text = render_comparison([located(legend)])
    results = section(text, "Results")

    assert "| Eval and best pool | Majority class | Location only | Text, nearest neighbours |" in results
    # Micro F1: location 0.060, text kNN 0.100 at its best k, words add +0.040 [+0.030, +0.050].
    assert "| 0.060 | 0.100 | +0.040 [+0.030, +0.050] |" in results
    # Macro F1: location 0.020, words add -0.010.
    assert "| 0.020 | 0.010 | -0.010 [-0.020, +0.000] |" in results


def test_a_pool_without_the_location_baseline_shows_a_dash(legend: Legend) -> None:
    results = section(render_comparison([make_variant(legend, "yes", 10)]), "Results")

    assert "| - | 0.100 | - |" in results


def test_the_takeaways_say_what_the_words_add_to_the_place(legend: Legend) -> None:
    pools = [located(legend), replace(located(legend, (0.3, 0.1)), landuse="no")]
    results = section(render_comparison(pools), "Results")

    assert (
        "**The words add to the place.** Nearest neighbours by text beat nearest neighbours by location "
        "alone on micro F1 in 2 of 2 pools, by +0.040 to +0.200"
    ) in results


def test_the_results_say_the_inputs_are_pinned(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    lead = text.split("# GeoReSeT Corpus Assessment\n", 1)[1].split("\n## Results", 1)[0]

    assert "Corpus tag `v2.2`" in lead
    assert "photos tag `v2.0`" in lead
    assert "not recomputed" in lead


def test_the_landscape_section_links_the_photo_cards_mosaics(legend: Legend) -> None:

    text = render_comparison([landscaped(legend)])

    assert "landscape_examples" not in text
    assert "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos#" in text


def test_a_hub_folder_reads_back_its_location_gap(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend, places=False)
    (folder / "location").mkdir()
    gap_table((0.1, 0.06), (0.01, 0.02)).write_parquet(folder / "location" / "gap.parquet")

    pool = hub_variant(folder)

    assert "*/location/gap.parquet" in SMALL_FILES
    assert pool.location is not None
    assert pool.location.height == 2


def test_refresh_drops_the_sections_the_rewrite_renamed(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10)]
    old = render_comparison(pools).replace(
        "## Limitations",
        "## Quick start\n\nOld.\n\n## How it works\n\nOld.\n\n## More results\n\nOld.\n\n## Limitations",
    )

    card = refresh_card(old, pools, [], [])

    assert "\nOld.\n" not in card


def test_refresh_puts_the_added_analyses_in_one_order(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10)]
    extras = "".join(
        f"## {name}\n\nBody of {name}.\n\n"
        for name in ("Text quality", "Photo flags", "Noise filters", "Location only", "Translated sentences")
    )
    live = render_comparison(pools).replace("## Limitations", f"{extras}## Limitations")

    card = refresh_card(live, pools, [], [])
    order = ["Translated sentences", "Location only", "Noise filters", "Photo flags", "Text quality"]

    assert [card.index(f"\n## {name}\n") for name in order] == sorted(
        card.index(f"\n## {name}\n") for name in order
    )
    assert card.index("\n## Detailed results\n") < card.index("\n## Translated sentences\n")


def test_refresh_renders_the_text_quality_section_again_from_its_summary(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10)]
    stale = "## Text quality\n\n![Corpus length](quality/corpus_length.png)\n\n"
    live = render_comparison(pools).replace("## Limitations", f"{stale}## Limitations")

    card = refresh_card(live, pools, [], [], rendered=["## Text quality\n\nFresh.\n\n"])

    assert "](quality/corpus_length.png)" not in card
    assert card.count("\n## Text quality\n") == 1
    assert "Fresh." in card


def test_links_to_missing_files_and_unlinked_figures_are_found() -> None:
    card = (
        "![Hero](assets/pipeline.png)\n[a](eunis/x/README.md) [b](https://example.org/y.png) [c](#results)\n"
        "![Gone](assets/landscape/scores.png)\n"
    )
    files = [
        "assets/pipeline.png",
        "eunis/x/README.md",
        "assets/quality/orphan.png",
        "eunis/x/assets/map.png",
    ]

    assert broken_links(card, files) == ["assets/landscape/scores.png"]
    assert orphan_figures(card, files) == ["assets/quality/orphan.png"]


def test_the_tags_describe_the_data_not_a_model_benchmark(legend: Legend) -> None:
    front = render_comparison([make_variant(legend, "yes", 10)]).split("\n---\n", 1)[0]

    assert "llm-evaluation" not in front
    for tag in ("worldcover", "geospatial"):
        assert f"\n- {tag}\n" in front


def test_the_words_takeaway_gives_the_macro_gap_too(legend: Legend) -> None:
    results = section(render_comparison([located(legend)]), "Results")

    assert "on macro F1 by -0.010 to -0.010" in results


def test_no_italics_are_nested_in_a_caption(legend: Legend) -> None:
    results = section(render_comparison([located(legend)]), "Results")

    for line in results.splitlines():
        if line.startswith("*Table:"):
            assert line.count("*") == 2, line


def test_the_results_config_says_the_neighbours_score_only_their_test_texts(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10), make_variant(legend, "no", 20)]
    small, large = (
        replace(pool, knn=replace(pool.knn, metrics=pool.knn.metrics.with_columns(sentences=pl.lit(count))))
        for pool, count in zip(pools, (1_800, 2_000), strict=True)
        if pool.knn is not None
    )

    bullet = (
        section(render_comparison([small, large]), "Using the data").split("- `results`", 1)[1].split("\n")[0]
    )

    assert "`texts` is the whole sample for `llm`" in bullet
    assert "only their test texts or places, those in the 20% of held-out regions" in bullet
    assert "(1,800 to 2,000 texts per pool)" in bullet


def test_the_results_config_says_what_low_and_high_are(legend: Legend) -> None:
    bullet = section(render_comparison([make_variant(legend, "yes", 10)]), "Using the data")

    assert (
        "the ends of their 95% interval (`_low`, `_high`: percentiles of 1,000 bootstrap resamples" in bullet
    )


def test_the_results_config_says_what_labels_counts(legend: Legend) -> None:
    bullet = section(render_comparison([make_variant(legend, "yes", 10)]), "Using the data")

    assert "`labels`, the number of classes macro F1 averages over" in bullet
