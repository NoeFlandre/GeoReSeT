"""Folder cards: one title scheme, nearest neighbours on every card that has them."""

import io
import json
from dataclasses import asdict, replace
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    card_title,
    knn_section,
    render_photo_card,
    render_worldcover_card,
)
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.comparison.figures import SIGNAL_FIGURE, TEXTS_FIGURE
from georeset_corpus_assessment.comparison.headline import text_takeaways
from georeset_corpus_assessment.layout import files_section
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.root_card import (
    apply_operations,
    checked,
    folder_card,
    hub_variant,
    refresh_operations,
)
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results


def one_level(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep level 1 only, as a WorldCover run has it."""
    return frame.filter(pl.col("level") == 1)


def test_titles_name_the_eval_then_the_pool() -> None:
    assert (
        card_title("eunis", "sentence", "yes")
        == "EUNIS habitats, corpus sentences: LFM2.5-2.6B, describes land use"
    )
    assert (
        card_title("worldcover", "sentence", "no", labelling_round="gemma4-e4b-p2fb4856")
        == "WorldCover land cover, corpus sentences: Gemma 4 E4B-it, does not"
    )
    assert (
        card_title("worldcover", "photo", "photos", captioner="lfm3_vl")
        == "WorldCover land cover, photo captions: LFM3-VL-2B captions"
    )
    assert card_title("eunis", "sentence", "yes", sentences="translated").endswith(
        "describes land use, translated"
    )


def test_photo_card_shows_its_nearest_neighbours(legend: Legend) -> None:
    rows = make_results(legend)
    card = render_photo_card(
        score_prefixes(rows, legend, prefixes=(1, 3)),
        summarize(rows),
        7,
        "gemma4",
        settings.PHOTO_DATASET_REVISION,
        knn=knn_results(),
    )
    assert "# GeoReSeT Corpus Assessment: EUNIS habitats, photo captions: " in card
    assert "## Nearest neighbours per caption" in card
    assert "most similar captions" in card
    assert "| k | Micro F1 L1 | L2 | L3 | Macro F1 L1 | L2 | L3 |" in card


def test_worldcover_card_shows_both_neighbour_experiments(legend: Legend) -> None:
    rows = make_results(legend)
    knn = knn_results()
    places = place_results()
    card = render_worldcover_card(
        one_level(score_prefixes(rows, legend, prefixes=(1, 3))),
        summarize(rows),
        9,
        settings.DEFAULT_ROUND,
        "no",
        knn=replace(knn, metrics=one_level(knn.metrics)),
        places=replace(places, metrics=one_level(places.metrics)),
    )
    assert (
        "# GeoReSeT Corpus Assessment: WorldCover land cover, corpus sentences: LFM2.5-2.6B, does not"
    ) in card
    assert "## Nearest neighbours per sentence" in card
    assert "## Nearest neighbours per place" in card
    assert "| k | Micro F1 L1 | Macro F1 L1 |" in card
    assert "Micro F1 at level 1, by how many sentences a place has:" in card


def test_cards_keep_only_the_levels_of_their_map(legend: Legend) -> None:
    rows = make_results(legend)
    scored = one_level(score_prefixes(rows, legend, prefixes=(1, 3)))
    photo = render_photo_card(
        scored, summarize(rows), 7, "lfm3_vl", "rev", task="worldcover", knn=knn_results()
    )
    sentence = render_worldcover_card(
        scored,
        summarize(rows),
        9,
        settings.DEFAULT_ROUND,
        "no",
        knn=knn_results(),
        places=place_results(),
    )
    for card in (photo, sentence):
        assert "| k | Micro F1 L1 | Macro F1 L1 |" in card
        assert "L3" not in card
    assert "Micro F1 at level 1, by how many sentences a place has:" in sentence


def test_neighbour_counts_come_from_the_scores_when_not_recorded() -> None:
    knn = replace(knn_results(), summary={})
    text = knn_section(knn, numbered=False)
    assert "the 2 sentences of the sample that lie in test regions." in text
    assert "1 of 2 hexagons" in text
    assert "more were left out" not in text


def test_label_comparison_uses_the_pools_as_written(legend: Legend) -> None:
    rows = make_results(legend)
    yes = Variant("yes", score_prefixes(rows, legend, (1, 3)), summarize(rows), 10)
    no = replace(yes, landuse="no", pool=20)
    better = score_prefixes(rows, legend, (1, 3)).with_columns(pl.col("micro_f1") + 0.5)
    matched = replace(
        yes,
        metrics=better,
        sentences="matched",
        folder="eunis/sentences/matched/lfm25/",
    )
    assert "micro F1 +0.000 to +0.000" in text_takeaways([yes, no, matched])


def test_takeaways_are_computed_from_the_scores(legend: Legend) -> None:
    rows = make_results(legend)
    yes = Variant("yes", score_prefixes(rows, legend, (1, 3)), summarize(rows), 10)
    no = replace(yes, landuse="no", pool=20)
    text = render_comparison([yes, no])
    assert "the language model beats the majority class in " in text
    assert "micro F1 +0.000 to +0.000 against the other sentences" in text


def test_card_names_the_corpus_tag(legend: Legend) -> None:
    rows = make_results(legend)
    yes = Variant("yes", score_prefixes(rows, legend, (1, 3)), summarize(rows), 10)
    text = render_comparison([yes])
    assert (
        f"at tag `{settings.SOURCE_DATASET_TAG}` (revision `{settings.SOURCE_DATASET_REVISION[:7]}`, unless"
    ) in text


def test_card_names_the_photo_tag_and_the_revision_the_photo_results_were_computed_at(
    legend: Legend,
) -> None:
    rows = make_results(legend)
    yes = Variant("yes", score_prefixes(rows, legend, (1, 3)), summarize(rows), 10)
    text = render_comparison([yes])
    assert (
        f"at tag `{settings.PHOTO_DATASET_TAG}` (revision `{settings.PHOTO_DATASET_REVISION[:7]}`). "
        f"The photo results were computed at revision `{settings.PHOTO_RESULTS_REVISION}`"
    ) in text


def write_photo_folder(folder: Path, legend: Legend) -> None:
    """Write a WorldCover photo folder as the Hub holds it, with a wrong card."""
    rows = make_results(legend)
    (folder / "knn").mkdir(parents=True)
    (folder / "llm").mkdir()
    one_level(score_prefixes(rows, legend, prefixes=(1, 3))).write_parquet(folder / "llm" / "metrics.parquet")
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": "gemma4",
        "task": "worldcover",
        "source_revision": settings.PHOTO_DATASET_REVISION,
        "model": settings.MODEL_ID,
        "model_revision": settings.MODEL_REVISION,
        "pool": 7,
        "summary": asdict(summarize(rows)),
    }
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
    knn = knn_results()
    one_level(knn.metrics).write_parquet(folder / "knn" / "metrics.parquet")
    knn.regions.write_parquet(folder / "knn" / "regions.parquet")


def test_a_photo_folder_card_is_rendered_from_its_hub_files(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "worldcover/photos/gemma4"
    write_photo_folder(folder, legend)
    card = folder_card(hub_variant(folder, "worldcover/photos/gemma4"), folder, "# Old\n", [])
    assert "WorldCover land cover, photo captions: Gemma 4 E4B-it captions" in card
    assert "## Nearest neighbours per caption" in card
    assert "sentences labelled by" not in card


def test_a_eunis_sentence_card_only_gets_its_new_title(tmp_path: Path, legend: Legend) -> None:
    rows = make_results(legend)
    variant = Variant(
        "no",
        score_prefixes(rows, legend, (1, 3)),
        summarize(rows),
        20,
        folder="eunis/sentences/no/lfm25/",
    )
    live = "---\nlicense: other\n---\n\n# GeoReSeT Corpus Assessment: land use = no\n\nBody.\n"
    card = folder_card(variant, tmp_path, live, ["llm/predictions.parquet"])
    assert card == (
        "---\nlicense: other\n---\n\n# GeoReSeT Corpus Assessment: "
        "EUNIS habitats, corpus sentences: LFM2.5-2.6B, does not\n\nBody.\n\n"
        + files_section(["llm/predictions.parquet"])
    )


def test_a_worldcover_sentence_card_is_rendered_from_its_hub_files(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "worldcover/sentences/no/lfm25"
    write_photo_folder(folder, legend)
    record = json.loads((folder / "summary.json").read_text())
    record.update(landuse="no", unit="sentence", captioner="")
    (folder / "summary.json").write_text(json.dumps(record))
    card = folder_card(hub_variant(folder, "worldcover/sentences/no/lfm25"), folder, "", [])
    assert "corpus sentences: LFM2.5-2.6B, does not" in card
    assert "## Nearest neighbours per sentence" in card


def test_one_refresh_rewrites_the_root_and_every_folder_card(tmp_path: Path, legend: Legend) -> None:
    name = "worldcover/photos/gemma4"
    write_photo_folder(tmp_path / name, legend)
    (tmp_path / name / "README.md").write_text("# Old\n")
    (tmp_path / "README.md").write_text("---\nconfigs:\n---\n\n## Maps\n")
    files = [
        f"{name}/{path}"
        for path in (
            "README.md",
            "llm/metrics.parquet",
            "knn/metrics.parquet",
            "assets/worldmap.png",
            "assets/knn_split.png",
        )
    ]
    knn = tmp_path / name / "knn" / "metrics.parquet"
    scores = [column for column in pl.read_parquet_schema(knn) if column.endswith("_f1")]
    pl.read_parquet(knn).with_columns(
        *(pl.col(score).alias(f"{score}_{end}") for score in scores for end in ("low", "high"))
    ).write_parquet(knn)

    operations = refresh_operations(tmp_path, [*files, "assets/quality/corpus_length.png"])

    paths = [operation.path_in_repo for operation in operations]
    assert paths == [
        "README.md",
        "assets/pipeline.png",
        SIGNAL_FIGURE,
        TEXTS_FIGURE,
        "assets/quality/corpus_length.png",
        "results/metrics.parquet",
        f"{name}/README.md",
    ]
    assert isinstance(operations[4], CommitOperationDelete)
    uploads = {op.path_in_repo: op.path_or_fileobj for op in operations if isinstance(op, CommitOperationAdd)}
    signal = uploads[SIGNAL_FIGURE]
    assert isinstance(signal, bytes)
    assert signal.startswith(b"\x89PNG")
    results = uploads["results/metrics.parquet"]
    assert isinstance(results, bytes)
    table = pl.read_parquet(io.BytesIO(results))
    assert table.group_by("method").len().sort("method").rows() == [("knn", 2), ("llm", 1)]
    folder = uploads[f"{name}/README.md"]
    assert isinstance(folder, bytes)
    assert b"## Nearest neighbours per caption" in folder


def test_each_pool_shows_the_corpus_revision_it_was_scored_on(tmp_path: Path, legend: Legend) -> None:
    rows = make_results(legend)
    old = Variant(
        "yes",
        score_prefixes(rows, legend, (1, 3)),
        summarize(rows),
        10,
        source_revision="a631910c0642911c64f43c0107df260a9ba75ee9",
    )
    live = (
        "# GeoReSeT Corpus Assessment: land use = yes\n\n"
        "- **Source:** [corpus](https://example.org), revision `2d89d7c`.\n"
    )
    card = folder_card(old, tmp_path, live, [])
    assert "revision `a631910`." in card


def test_a_worldcover_card_names_its_own_corpus_revision(legend: Legend) -> None:
    rows = make_results(legend)
    card = render_worldcover_card(
        one_level(score_prefixes(rows, legend, prefixes=(1, 3))),
        summarize(rows),
        9,
        settings.DEFAULT_ROUND,
        "yes",
        source_revision="890a7cc83296ee59e09e9a7e289e5811796b23cf",
    )
    assert "revision `890a7cc`" in card


def test_translated_runs_are_compared_with_their_matched_english(
    legend: Legend,
) -> None:
    rows = make_results(legend)
    yes = Variant("yes", score_prefixes(rows, legend, (1, 3)), summarize(rows), 10)
    translated = replace(yes, sentences="translated", folder="t/")
    matched = replace(yes, sentences="matched", folder="m/")
    text = render_comparison([yes, translated, matched])
    assert "**Non-English sentences, machine-translated**, against English sentences" in text


def test_a_card_that_links_a_missing_file_or_leaves_a_figure_out_is_refused() -> None:
    card = "![Chart](assets/results/signal.png)"
    with pytest.raises(ValueError, match=r"no such file: assets/results/signal\.png"):
        checked(card, [])
    with pytest.raises(ValueError, match=r"not on the card: assets/old\.png"):
        checked(card, ["assets/results/signal.png", "assets/old.png"])
    assert checked(card, ["assets/results/signal.png"]) == card


def test_operations_applied_to_a_local_tree_write_and_remove_files(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "old.png").write_bytes(b"old")

    apply_operations(
        tmp_path,
        [CommitOperationAdd("assets/results/signal.png", b"new"), CommitOperationDelete("assets/old.png")],
    )

    assert (tmp_path / "assets" / "results" / "signal.png").read_bytes() == b"new"
    assert not (tmp_path / "assets" / "old.png").exists()
