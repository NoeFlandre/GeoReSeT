"""Each published card keeps its frozen structure, and every table and figure carries its legend."""

from dataclasses import replace

import pytest
from georeset_common.skeleton import missing_legends, skeleton

from landuse_filter.adapters import card_guard, hub
from landuse_filter.application.card import CardFacts, MapFacts, render_card
from landuse_filter.application.datasets import SPECS
from tests.unit.test_card import facts
from tests.unit.test_hub_and_bucket import FakeApi, install

MAP = MapFacts(cells=3, located=15, labelled=15, share=0.66)


def _with_map(dataset: str) -> CardFacts:
    """Facts of a complete card with every optional section: failed rows and the map."""
    return replace(facts(dataset, labelled=386), world_map=MAP)


@pytest.mark.parametrize("dataset", sorted(SPECS))
def test_the_rendered_card_legends_every_table_and_figure(dataset):
    assert missing_legends(render_card(_with_map(dataset))) == []


@pytest.mark.parametrize("dataset", sorted(SPECS))
def test_the_rendered_card_keeps_the_order_of_its_published_snapshot(dataset):
    """The live card adds hand-written audit sections; all the renderer writes is in it."""
    snapshot = (
        card_guard.SKELETONS[f"NoeFlandre/{dataset}-landuse"].read_bytes().decode().splitlines()
    )
    rendered = iter(snapshot)
    assert all(line in rendered for line in skeleton(render_card(_with_map(dataset))).splitlines())


def test_the_card_names_a_takedown_route_and_a_changelog():
    card = render_card(_with_map("osm-polygon-description-tag"))
    assert "To have content removed, open a discussion on this repository." in card
    assert card.index("## Changelog") < card.index("## License and citation")


def _published(dataset: str) -> str:
    """A card with the published structure: the snapshot's headings, each table captioned."""
    return "".join(
        f"{line}\n\n" if not line.startswith("|") else f"Intro.\n\n{line}\n|---|\n\n*Table: t.*\n\n"
        for line in card_guard.SKELETONS[f"NoeFlandre/{dataset}-landuse"]
        .read_bytes()
        .decode()
        .splitlines()
    )


@pytest.mark.parametrize("dataset", sorted(SPECS))
def test_a_card_with_the_published_structure_passes(dataset):
    card_guard.check_card(f"NoeFlandre/{dataset}-landuse", _published(dataset))


def test_each_problem_is_reported_on_its_own_line():
    repo = "NoeFlandre/osm-polygon-description-tag-landuse"
    card = (
        _published("osm-polygon-description-tag").replace("\n\n*Table: t.*", "", 1) + "## Roadmap\n"
    )
    with pytest.raises(card_guard.CardStructureError) as error:
        card_guard.check_card(repo, card)
    lines = str(error.value).splitlines()
    assert lines[0] == f"The {repo} card breaks its lock:"
    assert "+## Roadmap" in lines
    assert lines[-1] == "no legend: | `decision` | Rows | Share | Meaning |"


def test_cards_of_other_repositories_are_not_locked():
    card_guard.check_card("someone/osm-polygon-description-tag-landuse", "# Anything\n")


def test_upload_refuses_a_broken_card_before_any_commit(monkeypatch, tmp_path):
    install(monkeypatch)
    readme, data = tmp_path / "README.md", tmp_path / "a.parquet"
    readme.write_text("# Not the card\n")
    data.write_text("x")
    with pytest.raises(card_guard.CardStructureError):
        hub.upload(
            "NoeFlandre/osm-polygon-website-tag-landuse",
            [(data, "labels/a.parquet"), (readme, "README.md")],
            "m",
        )
    assert FakeApi.commits == []


def test_upload_checks_only_the_card(monkeypatch, tmp_path):
    install(monkeypatch)
    card, other = tmp_path / "card.md", tmp_path / "notes.md"
    card.write_text(_published("osm-polygon-website-tag"))
    other.write_text("# Not the card\n")
    hub.upload(
        "NoeFlandre/osm-polygon-website-tag-landuse",
        [(other, "docs/README.md"), (card, "README.md")],
        "m",
    )
    assert [c[0] for c in FakeApi.commits] == ["commit"]
