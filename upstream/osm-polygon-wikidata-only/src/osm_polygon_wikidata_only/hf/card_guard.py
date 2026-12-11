"""Refuse a dataset card that drifts from its snapshot, or whose tables and figures lack a legend.

Each public dataset commits the skeleton of its card, its headings and table header rows, under
``card_skeletons/``. Every upload of ``README.md`` to one of those datasets goes through
:func:`check_card`, so a structural change to a card needs a deliberate update of its snapshot,
from ``src/osm_polygon_wikidata_only/hf/``::

    python -m georeset_common.skeleton write README.md card_skeletons/<dataset>.skeleton
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from georeset_common.skeleton import changes, missing_legends

from osm_polygon_wikidata_only.config.defaults import DEFAULT_REPO_ID, V2_REPO_ID

if TYPE_CHECKING:
    from collections.abc import Iterable

CARD_PATH = "README.md"
_SKELETON_DIR = Path(__file__).with_name("card_skeletons")
SKELETONS = {
    DEFAULT_REPO_ID: _SKELETON_DIR / "osm-polygon-wikidata-only.skeleton",
    V2_REPO_ID: _SKELETON_DIR / "osm-polygon-wikidata-and-wikipedia.skeleton",
}


class CardStructureError(ValueError):
    """A dataset card changed structure without a snapshot update, or lacks a legend."""


def check_card(repo_id: str, card: str) -> None:
    """Raise :class:`CardStructureError` when ``card`` breaks the lock of ``repo_id``'s card.

    Cards of other repositories, such as the Trackio mirrors, are not locked.
    """
    skeleton = SKELETONS.get(repo_id)
    if skeleton is None:
        return
    snapshot = skeleton.read_bytes().decode()
    problems = changes(card, snapshot) + [f"no legend: {line}" for line in missing_legends(card)]
    if problems:
        raise CardStructureError(f"The {repo_id} card breaks its lock:\n" + "\n".join(problems))


def check_commit(repo_id: str, operations: Iterable[Any]) -> None:
    """Check the dataset card that a commit of Hub ``operations`` to ``repo_id`` adds, if any."""
    for operation in operations:
        if operation.path_in_repo == CARD_PATH and hasattr(operation, "path_or_fileobj"):
            check_card(repo_id, Path(operation.path_or_fileobj).read_bytes().decode())


__all__ = ["CARD_PATH", "SKELETONS", "CardStructureError", "check_card", "check_commit"]
