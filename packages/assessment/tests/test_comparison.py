"""The root card: scores side by side, the folders, and the dataset configs."""

import re
from dataclasses import replace

import polars as pl
import pytest
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import breakdown
from georeset_corpus_assessment.comparison import (
    Variant,
    place_section,
    pool_landscape_section,
    pool_shared_section,
    render_comparison,
    splice_section,
)
from georeset_corpus_assessment.comparison.by_source import gold_mix, slice_cells
from georeset_corpus_assessment.comparison.headline import best_pools
from georeset_corpus_assessment.comparison.landscape_sections import landscape_lead
from georeset_corpus_assessment.comparison.results import results_exhibit
from georeset_corpus_assessment.configs import TAGS
from georeset_corpus_assessment.landscape import landscape
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from georeset_corpus_assessment.shared import shared_scores
from support import configs_of, knn_results, make_results, place_results


def make_variant(
    legend: Legend,
    landuse: str,
    pool: int,
    labelling_round: str = settings.DEFAULT_ROUND,
) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse=landuse,
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=pool,
        knn=knn_results(),
        places=place_results(),
        labelling_round=labelling_round,
    )


def test_gemma_pool_has_its_own_configs(legend: Legend) -> None:
    gemma = replace(
        make_variant(legend, "yes", 30, labelling_round="gemma4-e4b-p2fb4856"),
        knn=None,
        places=None,
    )
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma])
    assert "eunis/sentences/yes/gemma4/llm/predictions.parquet" in configs_of(text)["llm_predictions"]


def test_default_yes_predictions_are_the_default_config(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20)])
    assert (
        "- config_name: llm_predictions\n  data_files:\n"
        "  - eunis/sentences/no/lfm25/llm/predictions.parquet\n" in text
    )
    assert "  - eunis/sentences/yes/lfm25/llm/predictions.parquet\n  default: true\n" in text
    assert text.count("default: true") == 1


def test_pool_without_knn_lists_only_the_model_configs(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([make_variant(legend, "yes", 10), no])
    configs = configs_of(text)
    assert "eunis/sentences/no/lfm25/llm/predictions.parquet" in configs["llm_predictions"]
    assert configs["knn_predictions"] == ["eunis/sentences/yes/lfm25/knn/predictions.parquet"]


def test_no_pending_section_when_nothing_is_pending(legend: Legend) -> None:
    assert "## Pending" not in render_comparison([make_variant(legend, "yes", 10)])


def test_no_relevance_table_without_both_pools(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "### Does the land-use label matter?" not in text


def test_card_ends_with_limitations_licence_changelog_and_citation(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    ends = ["## Limitations", "## License", "## Changelog", "## Citation"]
    assert [text.index(section) for section in ends] == sorted(text.index(s) for s in ends)
    assert "open a discussion on this repository" in text
    assert "| v1.2 | 2026-12-09 |" in text
    assert "@misc{flandre2026georesetassessment," in text


def full_cell(variant: Variant, column: str, level: int) -> str:
    """Return a full-run score as the card shows it: value and 95% interval."""
    full = variant.metrics.filter(pl.col("prefix") == 3, pl.col("level") == level)
    row = full.to_dicts()[0]
    return f"{row[column]:.3f} [{row[f'{column}_low']:.3f}, {row[f'{column}_high']:.3f}]"


def cells(variant: Variant, prefix: str = "") -> str:
    return " | ".join(
        full_cell(variant, f"{prefix}{metric}_f1", level)
        for metric in ("micro", "macro")
        for level in (1, 2, 3)
    )


def test_a_pool_without_neighbours_has_no_neighbour_rows(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), knn=None, places=None)
    assert "Nearest neighbours, k=" not in render_comparison([yes])


def broken_down(legend: Legend, landuse: str = "yes") -> Variant:
    """Return a pool with its per-source and gold tables."""
    rows = make_results(legend)
    sources = pl.DataFrame({"id": ["s0", "s1", "s2"], "source": ["wikipedia", "wikipedia", "website"]})
    knn = rows.select("id", "gold_identifiers", "predicted").join(pl.DataFrame({"k": [1, 5]}), how="cross")
    return replace(
        make_variant(legend, landuse, 10),
        breakdown=breakdown(rows, knn, sources, legend),
    )


def test_pools_without_tables_have_no_breakdown_sections(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])

    assert "### Scores by source" not in text
    assert "### Gold classes" not in text
    assert "-by-source" not in text


def test_detail_tables_are_files_not_configs(legend: Legend) -> None:
    pools = [broken_down(legend), landscaped(legend), with_shared(legend, settings.DEFAULT_ROUND)]

    assert list(configs_of(render_comparison(pools))) == ["llm_predictions", "knn_predictions"]


def test_the_best_pools_leave_out_the_matched_control_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    matched = replace(
        make_variant(legend, "yes", 10, labelling_round="gemma4-e4b-p2fb4856"),
        sentences="matched",
        metrics=yes.metrics.with_columns(micro_f1=pl.lit(0.9)),
    )

    assert best_pools([yes, matched]) == [("EUNIS habitats, corpus sentences", yes)]


def landscaped(legend: Legend) -> Variant:
    """Return a photo pool with its tables per landscape-score bin."""
    rows = make_results(legend)
    knn = rows.select("id", "gold_identifiers", "predicted").join(pl.DataFrame({"k": [1, 5]}), how="cross")
    scores = pl.DataFrame({"id": ["s0", "s1", "s2"], "score": [0.9, 0.5, 0.1]})
    return replace(
        make_variant(legend, "photos", 50),
        places=None,
        folder="eunis/photos/gemma4/",
        unit="photo",
        captioner="gemma4",
        landscape=landscape(rows, knn, scores, legend),
    )


def test_a_photo_card_gives_its_scores_and_class_mix_per_third(
    legend: Legend,
) -> None:
    pool = landscaped(legend)
    assert pool.landscape is not None

    section = pool_landscape_section(pool, pool.landscape)

    assert section.startswith("## Landscape score\n")
    assert "not reweighted" in section
    assert (
        "| Third | Landscape scores | Photos | Micro F1 | Macro F1 "
        "| Gold classes | Neighbour photos | Neighbour micro F1 "
        "| Neighbour macro F1 |"
    ) in section
    assert "| bottom | 1.0e-01 to 1.0e-01 | 1 † | _0.000 [0.000, 0.000]_ |" in section
    assert "| top | 9.0e-01 to 9.0e-01 | 1 † | _1.000 [1.000, 1.000]_ |" in section


def test_a_photo_card_without_neighbours_leaves_their_columns_empty(
    legend: Legend,
) -> None:
    pool = replace(landscaped(legend), knn=None)
    assert pool.landscape is not None

    assert "| - | - | - |" in pool_landscape_section(pool, pool.landscape)


def test_a_section_is_spliced_before_any_anchor() -> None:
    card = "# Card\n\n## Results\n\nx\n\n## Files\n\ny\n"

    spliced = splice_section(card, "## Landscape score\n\nz\n\n", "Files")

    assert spliced.index("## Landscape score") < spliced.index("## Files")
    assert splice_section(spliced, "## Landscape score\n\nw\n\n", "Files") == (spliced.replace("z", "w"))


def test_pools_without_landscape_tables_have_no_landscape_section(
    legend: Legend,
) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])

    assert "### Scores by landscape score" not in text
    assert "landscape-" not in configs_of(text)


GEMMA_ROUND = "gemma4-e4b-p2fb4856"


def with_shared(legend: Legend, labelling_round: str) -> Variant:
    """Return a yes pool scored again on its first two sentences, s0 and s1."""
    rows = make_results(legend)
    knn = rows.select("id", "gold_identifiers", "predicted").with_columns(k=pl.lit(1))
    return replace(
        make_variant(legend, "yes", 10, labelling_round=labelling_round),
        folder=f"eunis/sentences/yes/{settings.ROUND_FOLDERS[labelling_round]}/",
        shared=shared_scores(rows, knn, pl.Series("id", ["s0", "s1"]), legend),
    )


def test_a_lone_labeller_has_no_shared_table(legend: Legend) -> None:
    text = render_comparison([with_shared(legend, settings.DEFAULT_ROUND)])

    assert "### Same sentences for both labellers" not in text


def test_a_folder_card_gives_its_scores_on_the_shared_sentences(
    legend: Legend,
) -> None:
    pool = with_shared(legend, settings.DEFAULT_ROUND)
    assert pool.shared is not None

    section = pool_shared_section(pool, pool.shared)

    assert section.startswith("## Same sentences as the other labeller\n")
    assert "Gemma 4 E4B-it" in section
    assert "| Method | Sentences | Micro F1 | Macro F1 |" in section
    assert "| Language model, whole sample | 3 |" in section
    assert "| Language model, shared sentences | 2 | 0.667 [0.000, 1.000] |" in section
    assert "| Nearest neighbours, k=1, shared test sentences | 2 |" in section


def test_a_section_is_added_at_the_end_of_a_card_without_the_anchor() -> None:
    card = "# Card\n\n## Results\n\nx\n"

    placed = place_section(card, "## Extra\n\nz\n\n", "Files")

    assert placed == "# Card\n\n## Results\n\nx\n\n## Extra\n\nz\n"
    assert place_section(placed, "## Extra\n\nw\n\n", "Files") == placed.replace("z", "w")


def test_a_folder_without_neighbours_gives_its_model_on_shared_sentences(
    legend: Legend,
) -> None:
    pool = replace(with_shared(legend, GEMMA_ROUND), knn=None, places=None)
    assert pool.shared is not None

    section = pool_shared_section(pool, pool.shared)

    assert "LFM2.5-2.6B labelled the corpus too" in section
    assert "Nearest neighbours" not in section


def test_neighbours_without_shared_test_sentences_get_no_shared_row(
    legend: Legend,
) -> None:
    pool = with_shared(legend, GEMMA_ROUND)
    assert pool.shared is not None
    model_only = pool.shared.filter(pl.col("method") == "model")

    section = pool_shared_section(pool, model_only)

    assert "Nearest neighbours, k=1, test sentences" in section
    assert "shared test sentences" not in section


def test_the_card_has_a_size(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "\nsize_categories:\n- 1M<n<10M\n" in text.split("\n---\n")[0]


def test_quick_start_filters_on_columns_every_config_has(legend: Legend) -> None:
    quick = (
        render_comparison([make_variant(legend, "yes", 10)])
        .split("## Using the data", 1)[1]
        .split("## Dataset structure", 1)[0]
    )
    filtered = re.findall(r'row\["(\w+)"\]', quick)
    assert filtered
    assert set(filtered) <= set(TAGS)


def test_every_table_and_figure_of_the_breakdown_and_landscape_sections_has_a_legend(legend: Legend) -> None:
    pools = [broken_down(legend), broken_down(legend, "no"), landscaped(legend)]
    assert missing_legends(render_comparison(pools)) == []
    landscape_pool = pools[-1]
    assert landscape_pool.landscape is not None
    assert missing_legends(pool_landscape_section(landscape_pool, landscape_pool.landscape)) == []


def test_root_card_changelog_lists_every_hub_tag_newest_first(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 50)])
    changelog = text.split("## Changelog\n", 1)[1].split("\n## ", 1)[0]
    tags = [
        line.split(" | ")[0].removeprefix("| ") for line in changelog.splitlines() if line.startswith("| v")
    ]

    assert tags == ["v2.1", "v2.0", "v1.4", "v1.3", "v1.2", "v1.1", "v1.0"]


def test_the_results_table_gives_micro_and_macro_f1_at_every_level(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    text = results_exhibit([yes])
    assert "| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 |" in text
    assert "L1 to L3 are the levels of the class tree" in text
    assert f"| LFM2.5-2.6B, describes land use | Language model | {cells(yes)} |" in text
    assert f"|  | Baseline: most common class | {cells(yes, 'baseline_')} |" in text


def test_the_results_table_adds_the_nearest_neighbours_of_a_pool(legend: Legend) -> None:
    text = results_exhibit([make_variant(legend, "yes", 10)])
    assert "|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |" in text
    assert "|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |" in text
    assert "|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |" in text
    assert "the k with the best micro F1" in text


def test_a_one_level_eval_without_neighbours_or_places_has_two_rows(legend: Legend) -> None:
    photos = replace(
        make_variant(legend, "photos", 50),
        places=None,
        folder="worldcover/photos/gemma4/",
        task="worldcover",
        unit="photo",
        captioner="gemma4",
    )
    text = results_exhibit([photos])
    assert "| Pool | Method | Micro F1 | Macro F1 |" in text
    assert "|  | Nearest neighbours, k=1 | 0.100 | 0.010 |" in text
    assert "per place" not in text
    assert "L1 to" not in text
    assert "Nearest neighbours" not in results_exhibit([replace(photos, knn=None)])


def test_a_source_without_gold_classes_shows_a_dash() -> None:
    assert gold_mix(pl.DataFrame({"identifier": [], "share": []})) == "-"


@pytest.mark.parametrize(
    ("changes", "lead"),
    [
        ([0.1, 0.2], "Photos that show more of the land are read better"),
        ([-0.1, -0.2], "Photos that show more of the land are not read better"),
        ([-0.1, 0.2], "Showing more of the land does not help everywhere"),
    ],
)
def test_the_landscape_lead_follows_the_signs_of_the_changes(changes: list[float], lead: str) -> None:
    assert landscape_lead(changes) == lead


def test_a_large_slice_is_not_marked_and_a_missing_one_is_a_dash() -> None:
    row = {"texts": 500, "micro_f1": 0.5, "micro_f1_low": 0.4, "micro_f1_high": 0.6}
    row |= {"macro_f1": 0.5, "macro_f1_low": 0.4, "macro_f1_high": 0.6}
    assert slice_cells(row)[0] == "500"
    assert slice_cells(None) == ["-", "-", "-"]
