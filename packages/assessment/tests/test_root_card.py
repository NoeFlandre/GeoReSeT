"""Refreshing the live root card from the folders already on the Hub."""

import json
from dataclasses import asdict
from pathlib import Path

import polars as pl

from georeset_corpus_assessment.breakdown import (
    BY_SOURCE,
    GOLD_LABELS,
    breakdown,
    write_breakdown,
)
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    landscape,
    write_landscape,
)
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.root_card import (
    SMALL_FILES,
    folder_card,
    hub_variant,
    refresh_card,
)
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from georeset_corpus_assessment.shared import SHARED_SCORES, shared_scores, write_shared
from support import configs_of, knn_results, make_results, place_results

FOREIGN_SECTION = "## Translated sentences\n\nScores on translated text.\n\n"
FOREIGN_CONFIG = (
    "- config_name: filters_eunis_rerun\n  data_files: eunis/sentences/*/*/filters/rerun.parquet\n"
)


FILES = [
    "extra/scores.parquet",
    "eunis/sentences/yes/lfm25/predictions.parquet",
    "worldcover/sentences/translated/lfm25/metrics.parquet",
    "eunis/sentences/yes/lfm25/filters/rerun.parquet",
]


def write_folder(folder: Path, legend: Legend, *, places: bool) -> None:
    """Write one pool's folder as the Hub holds it: KNN, and per place if asked."""
    rows = make_results(legend)
    (folder / "knn").mkdir(parents=True)
    score_prefixes(rows, legend, prefixes=(1, 3)).write_parquet(folder / "metrics.parquet")
    record = {
        "landuse": "photos",
        "labelling_round": "lfm25-dspark-p2fb4856",
        "unit": "photo",
        "captioner": "gemma4",
        "task": "worldcover",
        "pool": 7,
        "summary": asdict(summarize(rows)),
    }
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
    knn = knn_results()
    knn.metrics.write_parquet(folder / "knn" / "metrics.parquet")
    knn.regions.write_parquet(folder / "knn" / "regions.parquet")
    if places:
        (folder / "knn_places").mkdir()
        place_results().metrics.write_parquet(folder / "knn_places" / "metrics.parquet")


def test_a_hub_folder_reads_back_as_its_pool(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path / "worldcover/photos/gemma4", legend, places=False)

    pool = hub_variant(tmp_path / "worldcover/photos/gemma4", "worldcover/photos/gemma4")

    assert (pool.landuse, pool.task, pool.unit, pool.captioner, pool.pool) == (
        "photos",
        "worldcover",
        "photo",
        "gemma4",
        7,
    )
    assert pool.prefix == "worldcover/photos/gemma4/"
    assert pool.knn is not None
    assert pool.places is None
    assert not pool.polygon_map


def test_a_hub_folder_with_places_and_a_polygon_map(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend, places=True)
    (folder / "assets").mkdir()
    (folder / "assets" / "polygons.png").write_bytes(b"png")

    pool = hub_variant(folder)

    assert pool.places is not None
    assert pool.polygon_map


def live_card(tmp_path: Path, legend: Legend) -> tuple[str, list[Variant]]:
    """Return a published card with a section and a config written by another run."""
    write_folder(tmp_path / "pool", legend, places=True)
    pools = [hub_variant(tmp_path / "pool")]
    card = render_comparison(pools, ["old pending run"], [FOREIGN_SECTION], FILES)
    card = card.replace("configs:\n", f"configs:\n{FOREIGN_CONFIG}", 1)
    return card.replace("## Results", "## Results\n\nStale scores.\n", 1), pools


def test_refresh_rewrites_its_own_sections_and_keeps_the_others(tmp_path: Path, legend: Legend) -> None:
    live, pools = live_card(tmp_path, legend)

    card = refresh_card(live, pools, ["new pending run"], FILES)

    assert "Stale scores." not in card
    assert "old pending run" not in card
    assert "new pending run" in card
    assert card.count("## Translated sentences\n") == 1
    assert "<summary>Show</summary>\n\nScores on translated text." in card
    assert card.index("## Translated sentences") < card.index("## Limitations")


def test_refresh_drops_the_sections_of_the_earlier_long_card(tmp_path: Path, legend: Legend) -> None:
    live, pools = live_card(tmp_path, legend)
    old = live.replace("## Limitations", "## At a glance\n\nOld table.\n\n## Limitations")

    card = refresh_card(old, pools, [], FILES)

    assert "## At a glance" not in card


def test_refresh_keeps_configs_written_by_other_runs(tmp_path: Path, legend: Legend) -> None:
    live, pools = live_card(tmp_path, legend)

    card = refresh_card(live, pools, [], FILES)

    assert card.split("\n---\n", 1)[0].count(FOREIGN_CONFIG) == 1
    assert configs_of(card) == {
        "predictions": ["eunis/sentences/yes/lfm25/predictions.parquet"],
        "metrics": ["worldcover/sentences/translated/lfm25/metrics.parquet"],
        "filters_eunis_rerun": [],
    }


def test_refresh_of_its_own_card_changes_nothing(tmp_path: Path, legend: Legend) -> None:
    live, pools = live_card(tmp_path, legend)
    once = refresh_card(live, pools, ["run"], FILES)

    assert refresh_card(once, pools, ["run"], FILES) == once


def test_a_hub_folder_reads_back_its_breakdown(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "landuse-yes-lfm"
    write_folder(folder, legend, places=False)
    assert hub_variant(folder).breakdown is None
    rows = make_results(legend)
    sources = rows.select("id", source=pl.lit("website"))
    write_breakdown(folder, breakdown(rows, None, sources, legend))

    pool = hub_variant(folder)

    assert pool.breakdown is not None
    assert pool.breakdown.by_source["source"].unique().to_list() == ["website"]
    assert f"*/{BY_SOURCE}" in SMALL_FILES
    assert f"*/{GOLD_LABELS}" in SMALL_FILES


def test_refresh_drops_carried_over_configs_whose_files_are_gone_or_now_listed(
    tmp_path: Path, legend: Legend
) -> None:
    live, pools = live_card(tmp_path, legend)
    live = live.replace(
        "configs:\n",
        "configs:\n- config_name: landuse-yes-lfm-metrics\n  data_files: landuse-yes-lfm/metrics.parquet\n"
        "- config_name: eunis-sentences-yes-lfm-predictions\n"
        "  data_files: eunis/sentences/yes/lfm25/predictions.parquet\n",
        1,
    )

    card = refresh_card(live, pools, [], FILES)

    front = card.split("\n---\n", 1)[0]
    assert "landuse-yes-lfm-metrics" not in front
    assert "eunis-sentences-yes-lfm-predictions" not in front
    assert FOREIGN_CONFIG in front


def test_a_hub_folder_reads_back_its_landscape_tables(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "photos"
    write_folder(folder, legend, places=False)
    assert hub_variant(folder).landscape is None
    rows = make_results(legend)
    scores = rows.select("id", score=pl.lit(0.5))
    write_landscape(folder, landscape(rows, None, scores, legend))

    pool = hub_variant(folder)

    assert pool.landscape is not None
    assert f"*/{LANDSCAPE_SCORES}" in SMALL_FILES
    assert f"*/{LANDSCAPE_GOLD}" in SMALL_FILES


def test_a_photo_folder_card_gets_its_landscape_section(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "photos"
    write_folder(folder, legend, places=False)
    assert "## Landscape score" not in folder_card(hub_variant(folder), folder, "")
    rows = make_results(legend)
    scores = rows.select("id", score=pl.lit(0.5))
    write_landscape(folder, landscape(rows, None, scores, legend))

    card = folder_card(hub_variant(folder), folder, "")

    assert card.index("## Landscape score") < card.index("## Files")


def test_a_sentence_folder_card_gets_its_shared_section(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "sentences"
    write_folder(folder, legend, places=False)
    record = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    record.update(unit="sentence", landuse="no", captioner="")
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
    rows = make_results(legend)
    knn = rows.select("id", "gold_identifiers", "predicted").with_columns(k=pl.lit(1))
    write_shared(folder, shared_scores(rows, knn, rows["id"], legend))

    pool = hub_variant(folder)
    card = folder_card(pool, folder, "")

    assert pool.shared is not None
    assert card.rstrip().endswith("bootstrap interval in brackets.*")  # the section closes the card
    assert "## Same sentences as the other labeller" in card
    assert f"*/{SHARED_SCORES}" in SMALL_FILES
