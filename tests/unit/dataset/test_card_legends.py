"""Every table and figure the card generators write has an intro sentence and an italic caption."""

from __future__ import annotations

from georeset_common.skeleton import missing_legends

from osm_polygon_description_tag.dataset.stats_card import render_stats_block
from osm_polygon_description_tag.runtime.resources import dataset_card_template
from tests.unit.dataset.test_stats_block_characterisation import _full_stats


def test_the_stats_block_legends_every_table_and_figure() -> None:
    assert missing_legends(render_stats_block(_full_stats(), "c" * 64)) == []


def test_the_template_legends_its_hero_and_changelog() -> None:
    template = dataset_card_template().read_text(encoding="utf-8")
    assert missing_legends(template) == []
    assert "## Changelog" in template
    assert "To have content removed, open a discussion on this repository." in template
