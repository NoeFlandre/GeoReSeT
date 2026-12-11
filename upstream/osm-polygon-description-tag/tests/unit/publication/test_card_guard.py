"""Every commit that carries README.md keeps the frozen card structure and legends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
from georeset_common.skeleton import skeleton

from osm_polygon_description_tag.publication import hub_client
from osm_polygon_description_tag.runtime.resources import dataset_card_skeleton

if TYPE_CHECKING:
    from pathlib import Path

CARD = """---
license: odbl
---

Introduced.

| Metric | Value |
| --- | --- |
| Rows | 3 |

*Table: rows.*
"""


@dataclass
class _Operation:
    path_in_repo: str
    path_or_fileobj: object


@dataclass
class _Api:
    commits: list[dict[str, Any]] = field(default_factory=list)

    def create_commit(self, **kwargs: Any) -> object:
        self.commits.append(kwargs)
        return "commit"


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "card.skeleton"
    path.write_text(skeleton(CARD), encoding="utf-8")
    monkeypatch.setattr(hub_client, "dataset_card_skeleton", lambda: path)
    return path


def _commit(api: _Api, *operations: _Operation) -> object:
    """Commit the operations as the publishers do: each built by ``commit_operation_add``."""
    built = [
        hub_client.commit_operation_add(op.path_in_repo, op.path_or_fileobj) for op in operations
    ]
    return hub_client.create_dataset_commit(
        api, repo_id="r", operations=built, commit_message="m", parent_commit="p"
    )


@pytest.mark.usefixtures("snapshot")
def test_a_card_that_keeps_the_structure_is_committed(tmp_path: Path) -> None:
    api = _Api()
    readme = tmp_path / "README.md"
    readme.write_text(CARD, encoding="utf-8")
    assert _commit(api, _Operation("README.md", readme), _Operation("a.parquet", b"x")) == "commit"
    assert _commit(api, _Operation("README.md", CARD.encode())) == "commit"
    assert len(api.commits) == 2


@pytest.mark.usefixtures("snapshot")
def test_a_restructured_card_is_refused_before_the_commit() -> None:
    api = _Api()
    card = CARD.replace("Introduced.", "## Roadmap\n\nIntroduced.")
    with pytest.raises(hub_client.CardStructureError, match=r"\+## Roadmap"):
        _commit(api, _Operation("README.md", card.encode()))
    assert api.commits == []


@pytest.mark.usefixtures("snapshot")
def test_a_table_without_its_caption_is_refused() -> None:
    api = _Api()
    with pytest.raises(hub_client.CardStructureError, match=r"no legend: \| Metric \| Value \|"):
        _commit(api, _Operation("README.md", CARD.replace("*Table: rows.*", "").encode()))
    assert api.commits == []


@pytest.mark.usefixtures("snapshot")
def test_each_problem_is_reported_on_its_own_line() -> None:
    card = CARD.replace("Introduced.", "## Roadmap\n\nIntroduced.").replace("*Table: rows.*", "")
    with pytest.raises(hub_client.CardStructureError) as error:
        hub_client.check_card(card)
    lines = str(error.value).splitlines()
    assert "+## Roadmap" in lines
    assert lines[-1] == "no legend: | Metric | Value |"


@pytest.mark.usefixtures("snapshot")
def test_commits_without_a_card_are_not_checked() -> None:
    api = _Api()
    assert _commit(api, _Operation("stats.json", b"{}")) == "commit"


def test_the_packaged_snapshot_is_a_card_skeleton() -> None:
    lines = dataset_card_skeleton().read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# OSM Polygon Description Tag"
    assert "## Changelog" in lines
