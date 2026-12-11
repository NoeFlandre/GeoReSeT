"""The root card: scores side by side, the folders, and the dataset configs."""

import re
from dataclasses import replace

import polars as pl
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import breakdown
from georeset_corpus_assessment.comparison import (
    Variant,
    landscape_conclusion,
    place_section,
    pool_landscape_section,
    pool_shared_section,
    render_comparison,
    splice_section,
)
from georeset_corpus_assessment.configs import TAGS
from georeset_corpus_assessment.landscape import Landscape, landscape
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.publish import HERO
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from georeset_corpus_assessment.shared import shared_scores
from support import configs_of, knn_results, make_results, place_results

EUNIS_HEADER = (
    "| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 "
    "| Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |"
)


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


def full_value(variant: Variant, column: str, level: int) -> float:
    full = variant.metrics.filter(pl.col("prefix") == 3)
    return float(full.filter(pl.col("level") == level)[column][0])


def test_folders_table_lists_each_pool_with_its_size(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20)])
    yes_row = (
        "| [`eunis/sentences/yes/lfm25/`](eunis/sentences/yes/lfm25/README.md) "
        "| EUNIS habitats, corpus sentences | describes land use | 10 | LFM2.5-2.6B |"
    )
    no_row = (
        "| [`eunis/sentences/no/lfm25/`](eunis/sentences/no/lfm25/README.md) "
        "| EUNIS habitats, corpus sentences | does not | 20 | LFM2.5-2.6B |"
    )
    assert yes_row in text
    assert no_row in text


def test_gemma_pool_has_its_own_row_folder_and_configs(legend: Legend) -> None:
    gemma = replace(
        make_variant(legend, "yes", 30, labelling_round="gemma4-e4b-p2fb4856"),
        knn=None,
        places=None,
    )
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma])
    assert "Gemma 4 E4B-it, describes land use |" in text
    assert "[`eunis/sentences/yes/gemma4/`]" in text
    assert "eunis/sentences/yes/gemma4/predictions.parquet" in configs_of(text)["predictions"]


def test_default_yes_predictions_are_the_default_config(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20)])
    assert (
        "- config_name: predictions\n  data_files:\n  - eunis/sentences/no/lfm25/predictions.parquet\n"
        in text
    )
    assert "  - eunis/sentences/yes/lfm25/predictions.parquet\n  default: true\n" in text
    assert text.count("default: true") == 1


def test_pool_without_knn_lists_only_the_model_configs(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([make_variant(legend, "yes", 10), no])
    configs = configs_of(text)
    assert "eunis/sentences/no/lfm25/predictions.parquet" in configs["predictions"]
    assert configs["knn_metrics"] == ["eunis/sentences/yes/lfm25/knn/metrics.parquet"]
    assert configs["places_metrics"] == ["eunis/sentences/yes/lfm25/knn_places/metrics.parquet"]


def test_maps_show_each_pool_its_places_and_its_regions(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), polygon_map=True)
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([yes, no])
    assert "(eunis/sentences/yes/lfm25/assets/worldmap.png)" in text
    assert "(eunis/sentences/yes/lfm25/assets/polygons.png)" in text
    assert "(eunis/sentences/yes/lfm25/assets/knn_split.png)" in text
    assert "(eunis/sentences/no/lfm25/assets/worldmap.png)" in text
    assert "eunis/sentences/no/lfm25/assets/polygons.png" not in text
    assert "eunis/sentences/no/lfm25/assets/knn_split.png" not in text


def test_worldcover_and_photo_pools_get_their_own_sections(legend: Legend) -> None:
    worldcover = replace(
        make_variant(legend, "yes", 40),
        knn=None,
        places=None,
        folder="worldcover/sentences/yes/lfm25/",
        task="worldcover",
    )
    photos = replace(
        make_variant(legend, "photos", 50),
        knn=None,
        places=None,
        folder="eunis/photos/gemma4/",
        unit="photo",
        captioner="gemma4",
    )
    text = render_comparison([make_variant(legend, "yes", 10), worldcover, photos])
    assert "### WorldCover land cover, corpus sentences" in text
    assert "| Pool | Method | Micro F1 | Macro F1 |" in text
    assert "### EUNIS habitats, photo captions" in text
    assert "| Gemma 4 E4B-it captions |" in text
    assert "worldcover/sentences/yes/lfm25/predictions.parquet" in configs_of(text)["predictions"]
    assert "(eunis/photos/gemma4/assets/worldmap.png)" in text
    assert text.count("default: true") == 1


def test_pending_work_is_listed_after_the_results(legend: Legend) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10)],
        pending=["WorldCover on photo captions: running."],
    )
    assert "## Pending\n" in text
    assert "\n- WorldCover on photo captions: running.\n" in text
    assert text.index("## Results") < text.index("## Pending")


def test_no_pending_section_when_nothing_is_pending(legend: Legend) -> None:
    assert "## Pending" not in render_comparison([make_variant(legend, "yes", 10)])


def test_card_goes_from_purpose_to_results_to_use(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    order = ["> **Can a language model", "## Results", "## Quick start", "## How it works"]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)
    assert "## Table of contents" not in text


def test_full_tables_are_folded_under_more_results(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    more = text.split("## More results")[1].split("## Limitations")[0]
    assert "<summary>Every pool and method, at every level</summary>" in more
    assert EUNIS_HEADER in more
    assert "<summary>Maps</summary>" in more


def test_card_shows_the_pipeline_right_under_its_title(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    title = "# GeoReSeT Corpus Assessment\n\n"
    intro = "How a text is scored, from the text to the land-cover map at its place:\n\n"
    assert text[text.index(title) + len(title) :].startswith(f"{intro}![The eval: ")
    assert f"]({HERO})\n" in text


def test_no_relevance_table_without_both_pools(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "### Does the land-use label matter?" not in text


def test_sections_from_other_runs_are_kept_before_the_pending_list(
    legend: Legend,
) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10)],
        pending=["More to come."],
        extras=["## Text quality\n\nScores by source.\n"],
    )
    assert (
        "## Text quality\n\n<details>\n<summary>Show</summary>\n\nScores by source.\n\n</details>"
    ) in text
    assert text.index("## Results") < text.index("## Text quality")
    assert text.index("## Text quality") < text.index("## Pending")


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


def test_results_give_micro_and_macro_f1_at_every_level(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    text = render_comparison([yes])
    assert EUNIS_HEADER in text
    assert f"| LFM2.5-2.6B, describes land use | Language model | {cells(yes)} |" in text
    assert f"|  | Baseline: most common class | {cells(yes, 'baseline_')} |" in text


def test_results_add_the_nearest_neighbours_of_a_pool(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert ("|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |") in text
    assert (
        "|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |"
    ) in text
    assert ("|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |") in text


def test_a_pool_without_neighbours_has_no_neighbour_rows(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), knn=None, places=None)
    assert "Nearest neighbours, k=" not in render_comparison([yes])


def test_photo_knn_without_places_lists_its_knn_but_no_place_configs(
    legend: Legend,
) -> None:
    photos = replace(
        make_variant(legend, "photos", 50),
        places=None,
        folder="worldcover/photos/gemma4/",
        task="worldcover",
        unit="photo",
        captioner="gemma4",
    )
    text = render_comparison([make_variant(legend, "yes", 10), photos])
    configs = configs_of(text)
    assert "worldcover/photos/gemma4/knn/metrics.parquet" in configs["knn_metrics"]
    assert not any("photos" in path for path in configs["places_metrics"])
    assert "|  | Nearest neighbours, k=1 | 0.100 | 0.010 |" in text
    assert text.count("Nearest neighbours per place, k=") == 1


def test_relevance_table_compares_the_yes_and_no_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    no = make_variant(legend, "no", 20)
    text = render_comparison([yes, no])
    row = " | ".join(
        f"{full_cell(yes, column, 1)} | {full_cell(no, column, 1)} "
        f"| {full_value(yes, column, 1) - full_value(no, column, 1):+.3f}"
        for column in ("micro_f1", "macro_f1")
    )
    assert "### Does the land-use label matter?" in text
    assert f"| EUNIS habitats, corpus sentences | LFM2.5-2.6B | {row} |" in text


def test_headline_gives_each_eval_its_best_pool(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    text = render_comparison([yes])
    model = " | ".join(full_cell(yes, column, 1) for column in ("micro_f1", "macro_f1"))
    assert (f"| EUNIS habitats, corpus sentences<br>*LFM2.5-2.6B, describes land use* | {model} | ") in text


def broken_down(legend: Legend, landuse: str = "yes") -> Variant:
    """Return a pool with its per-source and gold tables."""
    rows = make_results(legend)
    sources = pl.DataFrame({"id": ["s0", "s1", "s2"], "source": ["wikipedia", "wikipedia", "website"]})
    knn = rows.select("id", "gold_identifiers", "predicted").join(pl.DataFrame({"k": [1, 5]}), how="cross")
    return replace(
        make_variant(legend, landuse, 10),
        breakdown=breakdown(rows, knn, sources, legend),
    )


def test_scores_by_source_list_each_slice_with_its_size(legend: Legend) -> None:
    text = render_comparison([broken_down(legend)])

    assert "## Results" in text
    assert "### Scores by source" in text
    assert (
        "| Pool | Source | Texts | Micro F1 | Macro F1 "
        "| Gold classes | Neighbour texts | Neighbour micro F1 "
        "| Neighbour macro F1 |"
    ) in text
    # The model hits s0 and misses s1 (truncated); s2 is a miss on website.
    assert (
        "| LFM2.5-2.6B, describes land use | wikipedia | 2 † "
        "| _0.667 [0.000, 1.000]_ | _0.667 [0.000, 1.000]_ | `MA2` 100% |"
    ) in text
    assert "|  | website | 1 † | _0.000 [0.000, 0.000]_ " in text


def test_large_slices_are_not_marked(legend: Legend) -> None:
    pool = broken_down(legend)
    tables = pool.breakdown
    assert tables is not None
    large = replace(
        pool,
        breakdown=replace(tables, by_source=tables.by_source.with_columns(texts=pl.lit(500))),
    )

    text = render_comparison([large])

    assert "| wikipedia | 500 | 0.667 [0.000, 1.000] | 0.667 [0.000, 1.000] |" in text
    assert "fewer than 100 texts" in text


def test_a_pool_without_neighbours_leaves_their_columns_empty(legend: Legend) -> None:
    pool = broken_down(legend)
    tables = pool.breakdown
    assert tables is not None
    no_knn = replace(
        pool,
        knn=None,
        places=None,
        breakdown=replace(
            tables,
            by_source=tables.by_source.filter(pl.col("method") == "model"),
        ),
    )

    text = render_comparison([no_knn])

    assert "| `MA2` 100% | - | - | - |" in text


def test_gold_classes_are_shared_out_per_pool(legend: Legend) -> None:
    text = render_comparison([broken_down(legend), broken_down(legend, "no")])

    assert "### Gold classes" in text
    assert "| Class | LFM2.5-2.6B, describes land use | LFM2.5-2.6B, does not |" in text
    assert "| `MA2` Littoral | 100.0% (3) | 100.0% (3) |" in text
    assert "counted once per text that holds it" in text


def test_a_class_missing_from_a_pool_shows_a_dash(legend: Legend) -> None:
    pool = broken_down(legend)
    tables = pool.breakdown
    assert tables is not None
    urban = pl.DataFrame(
        [("model", "all", 1, "URBAN", None, 2, 1.0, 1.0)],
        schema=tables.gold_labels.schema,
        orient="row",
    )
    other = replace(pool, breakdown=replace(tables, gold_labels=urban))

    text = render_comparison([pool, other])

    assert "| `MA2` Littoral | 100.0% (3) | - |" in text
    assert "| `URBAN` | - | 100.0% (2) |" in text


def test_pools_without_tables_have_no_breakdown_sections(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])

    assert "### Scores by source" not in text
    assert "### Gold classes" not in text
    assert "-by-source" not in text


def test_breakdown_tables_are_dataset_configs(legend: Legend) -> None:
    text = render_comparison([broken_down(legend)])

    configs = configs_of(text)
    assert configs["by_source"] == ["eunis/sentences/yes/lfm25/breakdown/by_source.parquet"]
    assert configs["gold_labels"] == ["eunis/sentences/yes/lfm25/breakdown/gold_labels.parquet"]


def test_at_a_glance_leaves_out_the_matched_control_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    matched = replace(
        make_variant(legend, "yes", 10, labelling_round="gemma4-e4b-p2fb4856"),
        sentences="matched",
        metrics=yes.metrics.with_columns(micro_f1=pl.lit(0.9)),
    )

    results = render_comparison([yes, matched]).split("## Results")[1]

    row = results.split("| EUNIS habitats, corpus sentences<br>")[1].split("\n")[0]
    assert row.startswith("*LFM2.5-2.6B, describes land use* |")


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


def test_root_card_folds_the_landscape_charts_under_more_results(
    legend: Legend,
) -> None:
    text = render_comparison([landscaped(legend)])

    folded_at = text.index("<summary>Does a photo that shows more of the land help?</summary>")
    assert folded_at > text.index("<summary>Every pool and method, at every level")
    assert text.index("### Scores by landscape score") > folded_at
    assert "google/siglip2-base-patch16-224" in text
    for image in (
        "assets/landscape_examples.jpg",
        "assets/landscape.png",
        "assets/landscape_classes.png",
    ):
        assert f"({image})" in text
    assert "| Third |" not in text


def test_the_landscape_section_ends_with_its_conclusion(legend: Legend) -> None:
    text = render_comparison([landscaped(legend)])

    # s2 has the lowest score and is a miss; s0 has the highest and is a hit.
    name = legend.name_of("MA2")
    assert (
        "**In short:** from the lowest to the highest tenth, micro F1 changes by "
        "+1.00 on EUNIS habitats. Within one class, from the bottom to the top "
        f"third, F1 rises for {name}. Meanwhile the class mix shifts: {name} goes "
        "from 1 photos in the bottom third to 1 in the top one.\n"
    ) in text


def with_classes(tables: Landscape) -> Landscape:
    """Add two frequent classes: Y rises from the bottom to the top third, Z not."""
    rows = [
        (binning, part, 1, identifier, f"Class {identifier}", 9, 0.5, 0.5, f1)
        for identifier, low, high in (("Y", 0.1, 0.9), ("Z", 0.5, 0.5))
        for binning, part, f1 in (
            ("tercile", 1, low),
            ("tercile", 3, high),
            ("decile", 1, low),
        )
    ]
    added = pl.DataFrame(rows, schema=tables.classes.schema, orient="row")
    return replace(tables, classes=pl.concat([tables.classes, added]))


def test_a_fall_as_the_best_class_leaves_is_put_down_to_the_class_mix(
    legend: Legend,
) -> None:
    pool = landscaped(legend)
    tables = landscape(
        make_results(legend),
        None,
        pl.DataFrame({"id": ["s0", "s1", "s2"], "score": [0.1, 0.5, 0.9]}),
        legend,
    )

    text = landscape_conclusion([("EUNIS habitats, photo captions", [(pool, with_classes(tables))])])

    assert "changes by -1.00 on EUNIS habitats" in text
    assert (f"F1 rises for Class Y; stays flat for Class Z; falls for {legend.name_of('MA2')}.") in text
    # The bottom third is s0, a hit: MA2 scores 1.00, as the whole third does.
    assert not text.endswith("not the captions.")


def test_a_fall_as_an_easy_class_leaves_is_put_down_to_the_class_mix(
    legend: Legend,
) -> None:
    pool = landscaped(legend)
    tables = landscape(
        make_results(legend),
        None,
        pl.DataFrame({"id": ["s0", "s1", "s2"], "score": [0.1, 0.5, 0.9]}),
        legend,
    )
    # X leaves the top third and scores 0.95 at the bottom, where all score 0.50.
    easy = pl.DataFrame(
        [("tercile", 1, 1, "X", "Class X", 9, 0.95, 0.95, 0.95)],
        schema=tables.classes.schema,
        orient="row",
    )
    bottom = (pl.col("binning") == "tercile") & (pl.col("bin") == 1)
    tables = replace(
        tables,
        classes=pl.concat([tables.classes, easy]),
        scores=tables.scores.with_columns(micro_f1=pl.when(bottom).then(0.5).otherwise(pl.col("micro_f1"))),
    )

    text = landscape_conclusion([("EUNIS habitats, photo captions", [(pool, tables)])])

    assert "Class X goes from 9 photos in the bottom third to 0 in the top one" in text
    assert text.endswith(
        "than on the rest (Class X 0.95 against 0.50 overall), so their leaving "
        "pulls the score down: part of the overall fall is the class mix, not the "
        "captions."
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


def test_landscape_tables_are_dataset_configs(legend: Legend) -> None:
    text = render_comparison([landscaped(legend)])

    configs = configs_of(text)
    assert configs["landscape_metrics"] == ["eunis/photos/gemma4/landscape/metrics.parquet"]
    assert configs["landscape_gold_labels"] == ["eunis/photos/gemma4/landscape/gold_labels.parquet"]
    assert configs["landscape_classes"] == ["eunis/photos/gemma4/landscape/classes.parquet"]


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


def test_root_card_compares_the_labellers_on_their_shared_sentences(
    legend: Legend,
) -> None:
    pools = [
        with_shared(legend, settings.DEFAULT_ROUND),
        with_shared(legend, GEMMA_ROUND),
    ]

    text = render_comparison(pools)

    assert "### Same sentences for both labellers" in text
    assert ("| Eval | Sentences | Shared | LFM2.5-2.6B | Gemma 4 E4B-it | Difference |") in text
    # s0 is a hit and s1 a truncated miss: P = 1, R = 1/2.
    assert (
        "| EUNIS habitats, corpus sentences | describes land use | 2 "
        "| 0.667 [0.000, 1.000] | 0.667 [0.000, 1.000] | +0.000 |"
    ) in text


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


def test_shared_scores_are_a_dataset_config(legend: Legend) -> None:
    text = render_comparison([with_shared(legend, settings.DEFAULT_ROUND)])

    assert configs_of(text)["shared_metrics"] == ["eunis/sentences/yes/lfm25/shared/metrics.parquet"]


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


def test_knn_regions_are_a_dataset_config_and_the_card_has_a_size(
    legend: Legend,
) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert configs_of(text)["knn_regions"] == ["eunis/sentences/yes/lfm25/knn/regions.parquet"]
    assert "\nsize_categories:\n- 1M<n<10M\n" in text.split("\n---\n")[0]


def test_quick_start_filters_on_columns_every_config_has(legend: Legend) -> None:
    quick = (
        render_comparison([make_variant(legend, "yes", 10)])
        .split("## Quick start", 1)[1]
        .split("## How", 1)[0]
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


def test_root_card_says_which_corpus_and_photo_releases_its_results_describe(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 50)])
    results = text[text.index("## Results") : text.index("## Quick start")]

    assert f"tag `{settings.SOURCE_DATASET_TAG}`" in results
    assert f"tag `{settings.PHOTO_DATASET_TAG}`" in results
    assert "not recomputed" in results


def test_root_card_changelog_lists_every_hub_tag_newest_first(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 50)])
    changelog = text.split("## Changelog\n", 1)[1].split("\n## ", 1)[0]
    tags = [
        line.split(" | ")[0].removeprefix("| ") for line in changelog.splitlines() if line.startswith("| v")
    ]

    assert tags == ["v2.0", "v1.4", "v1.3", "v1.2", "v1.1", "v1.0"]
