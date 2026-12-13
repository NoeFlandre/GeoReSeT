"""The root card: scores side by side, the folders, and the dataset configs."""

import re
from dataclasses import replace

import polars as pl
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.comparison import (
    Variant,
    best_k,
    render_comparison,
    splice_section,
)
from georeset_corpus_assessment.comparison.headline import best_pools
from georeset_corpus_assessment.comparison.results import results_exhibit
from georeset_corpus_assessment.configs import TAGS
from georeset_corpus_assessment.knn import CARD_K
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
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


def test_the_best_pools_leave_out_the_matched_control_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    matched = replace(
        make_variant(legend, "yes", 10, labelling_round="gemma4-e4b-p2fb4856"),
        sentences="matched",
        metrics=yes.metrics.with_columns(micro_f1=pl.lit(0.9)),
    )

    assert best_pools([yes, matched]) == [("EUNIS habitats, corpus sentences", yes)]


def test_a_section_is_spliced_before_any_anchor() -> None:
    card = "# Card\n\n## Results\n\nx\n\n## Files\n\ny\n"

    spliced = splice_section(card, "## Notes\n\nz\n\n", "Files")

    assert spliced.index("## Notes") < spliced.index("## Files")
    assert splice_section(spliced, "## Notes\n\nw\n\n", "Files") == (spliced.replace("z", "w"))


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


def test_every_table_and_figure_of_the_card_has_a_legend(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10), make_variant(legend, "no", 10)]
    assert missing_legends(render_comparison(pools)) == []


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
    assert f"|  | Nearest neighbours, k={CARD_K} | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |" in text
    assert (
        f"|  | Nearest neighbours per place, k={CARD_K} | 0.350 | 0.450 | 0.550 | 0.010 | 0.020 | 0.030 |"
        in text
    )
    assert "|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |" in text
    assert "k = 25, fixed in advance" in text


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
    assert f"|  | Nearest neighbours, k={CARD_K} | 0.100 | 0.010 |" in text
    assert "per place" not in text
    assert "L1 to" not in text
    assert "Nearest neighbours" not in results_exhibit([replace(photos, knn=None)])


def test_best_k_is_the_k_with_the_best_level_one_micro_f1_the_smallest_on_a_tie() -> None:
    metrics = pl.DataFrame({"k": [1, 5, 10, 10], "level": [1, 1, 1, 2], "micro_f1": [0.4, 0.5, 0.5, 0.9]})

    assert best_k(metrics) == 5
