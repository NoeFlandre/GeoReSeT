"""The card keeps its frozen structure, and every table and figure carries its legend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import huggingface_hub
import pytest
from georeset_common.skeleton import missing_legends, skeleton

from osm_polygon_website_tag.publishing import card_guard, publish, release
from osm_polygon_website_tag.reporting.card_rendering import render_markdown
from tests.fixtures.card import _golden_geometry_stats, _sentence_card_stats

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SCHEMA_HEADER = r"\| Column \| Type \| Nullable \|"
# The real large-folder uploader, bound before conftest closes it for every test.
REAL_UPLOAD_FOLDER = publish._upload_folder


def _full_card() -> str:
    """The card with every optional section: languages, sentences and both hostname tables."""
    return render_markdown(_sentence_card_stats(), geometry=_golden_geometry_stats())


def test_the_full_card_renders_the_frozen_structure() -> None:
    assert skeleton(_full_card()) == card_guard.SKELETON.read_text(encoding="utf-8")


def test_the_full_card_legends_every_table_and_figure() -> None:
    assert missing_legends(_full_card()) == []


def test_the_card_names_a_takedown_route_and_a_changelog() -> None:
    card = _full_card()
    assert "To have content removed, open a discussion on this repository." in card
    assert card.index("## Changelog") < card.index("## Citation")


def test_a_folder_whose_card_keeps_the_structure_passes(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(_full_card(), encoding="utf-8")
    card_guard.check_folder_card(tmp_path)


def test_a_folder_without_a_card_passes(tmp_path: Path) -> None:
    card_guard.check_folder_card(tmp_path)


def test_a_restructured_card_is_refused(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(_full_card() + "\n## Roadmap\n", encoding="utf-8")
    with pytest.raises(card_guard.CardStructureError, match=r"\+## Roadmap"):
        card_guard.check_folder_card(tmp_path)


def test_a_table_without_its_caption_is_refused(tmp_path: Path) -> None:
    card = _full_card().replace("*Table: the public polygon schema.*", "")
    (tmp_path / "README.md").write_text(card, encoding="utf-8")
    with pytest.raises(card_guard.CardStructureError, match=f"no legend: {SCHEMA_HEADER}"):
        card_guard.check_folder_card(tmp_path)


def test_each_problem_is_reported_on_its_own_line(tmp_path: Path) -> None:
    card = _full_card().replace("*Table: the public polygon schema.*", "") + "\n## Roadmap\n"
    (tmp_path / "README.md").write_text(card, encoding="utf-8")
    with pytest.raises(card_guard.CardStructureError) as error:
        card_guard.check_folder_card(tmp_path)
    lines = str(error.value).splitlines()
    assert "+## Roadmap" in lines
    assert lines[-1] == "no legend: | Column | Type | Nullable |"


def _upload_card_files(folder: Path) -> None:
    release._upload_card_files(folder, repo_id="r", repo_kind="dataset", files=())


def _upload_folder(folder: Path) -> None:
    REAL_UPLOAD_FOLDER(folder, repo_id="r", repo_kind="dataset", artifact_paths=[])


@pytest.mark.parametrize("upload", [_upload_card_files, _upload_folder])
def test_both_uploaders_refuse_a_broken_card_before_any_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upload: Callable[[Path], None]
) -> None:
    calls: list[dict[str, object]] = []
    for name in ("upload_folder", "upload_large_folder"):
        monkeypatch.setattr(huggingface_hub, name, lambda **kwargs: calls.append(kwargs))
    (tmp_path / "README.md").write_text("# Not the card\n", encoding="utf-8")
    with pytest.raises(card_guard.CardStructureError):
        upload(tmp_path)
    assert calls == []
