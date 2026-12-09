"""The publisher refuses a card that drifts from its snapshot or lacks a legend."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from osm_polygon_wikidata_only.config.defaults import DEFAULT_REPO_ID, V2_REPO_ID
from osm_polygon_wikidata_only.hf._publication.language_card import (
    _render_language_card_section,
)
from osm_polygon_wikidata_only.hf.card_guard import (
    CardStructureError,
    check_card,
    check_commit,
)
from osm_polygon_wikidata_only.hf.language_split_release import LanguageSplitVersion
from osm_polygon_wikidata_only.hf.minimal_card import SentenceCoverage, render_minimal_card
from osm_polygon_wikidata_only.hf.uploader import StubHfHub, upload_card, upload_files
from tests.hf.test_minimal_card import _snapshot

if TYPE_CHECKING:
    from pathlib import Path

V1_SNAPSHOT = replace(
    _snapshot(),
    repo_id=DEFAULT_REPO_ID,
    title="OSM Polygon Wikidata, Wikipedia and Wikivoyage",
    sentence_rows=None,
    sentence_coverage=None,
)
V2_SNAPSHOT = replace(
    V1_SNAPSHOT,
    repo_id=V2_REPO_ID,
    title="OSM Polygon Wikidata + Wikipedia, V2",
    sentence_rows=30,
    sentence_coverage=SentenceCoverage(eligible_units=3, supported_units=2, unsupported_units=1),
)


def _v1_card() -> str:
    return render_minimal_card(V1_SNAPSHOT)


def _v2_card() -> str:
    """The V2 card as published: the rendered card, then the sections other releases own."""
    language = _render_language_card_section(
        LanguageSplitVersion.V2, ["wikipedia_documents_by_language"], ["en", "unknown"]
    )
    reproducibility = "## Reproducibility\n\nRun V2 explicitly.\n\n"
    return render_minimal_card(V2_SNAPSHOT) + "\n" + reproducibility + language


@pytest.mark.parametrize(("repo_id", "card"), [(DEFAULT_REPO_ID, _v1_card), (V2_REPO_ID, _v2_card)])
def test_the_rendered_cards_keep_their_snapshot_and_legends(repo_id: str, card) -> None:
    check_card(repo_id, card())


def test_a_changed_structure_is_refused() -> None:
    card = _v1_card().replace("## Schema\n", "## Columns\n")

    with pytest.raises(CardStructureError, match="Columns"):
        check_card(DEFAULT_REPO_ID, card)


def test_tables_without_a_caption_are_refused_one_per_line() -> None:
    card = (
        _v1_card()
        .replace("*Table: headline counts, by polygon row, polygon identity and document.*\n", "")
        .replace("*Table: polygons, documents and text coverage by continent.*\n", "")
    )

    with pytest.raises(CardStructureError) as error:
        check_card(DEFAULT_REPO_ID, card)

    continent = next(line for line in card.splitlines() if line.startswith("| Continent |"))
    assert str(error.value) == (
        f"The {DEFAULT_REPO_ID} card breaks its lock:\n"
        f"no legend: | Metric | Value |\nno legend: {continent}"
    )


def test_cards_of_other_repositories_are_not_locked() -> None:
    check_card("NoeFlandre/osm-polygon-wikidata-only-trackio", "# Anything\n\n| a |\n| --- |\n")


def test_a_commit_is_checked_only_for_the_card_it_adds(tmp_path: Path) -> None:
    drifted = tmp_path / "drifted.md"
    drifted.write_text("# Not the card\n", encoding="utf-8")

    check_commit(
        DEFAULT_REPO_ID,
        [
            CommitOperationDelete(path_in_repo="README.md"),
            CommitOperationAdd(path_in_repo="docs/README.md", path_or_fileobj=str(drifted)),
        ],
    )

    with pytest.raises(CardStructureError):
        check_commit(
            DEFAULT_REPO_ID,
            [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(drifted))],
        )


def test_upload_files_refuses_a_drifted_card_before_committing(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(_v1_card().replace("## Changelog\n", ""), encoding="utf-8")
    hub = StubHfHub()

    with pytest.raises(CardStructureError):
        upload_files(DEFAULT_REPO_ID, [(readme, "README.md")], hub=hub, commit_message="card")

    assert hub.commits == []


def test_upload_files_commits_a_card_that_keeps_its_structure(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(_v2_card(), encoding="utf-8")
    hub = StubHfHub()

    upload_files(V2_REPO_ID, [(readme, "README.md")], hub=hub, commit_message="card")

    assert len(hub.commits) == 1


def test_upload_card_refuses_a_drifted_card() -> None:
    hub = StubHfHub()

    with pytest.raises(CardStructureError):
        upload_card(V2_REPO_ID, _v1_card(), hub=hub)

    assert hub.uploads == []
