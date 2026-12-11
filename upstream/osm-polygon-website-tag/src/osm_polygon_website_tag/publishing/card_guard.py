"""Refuse to upload a dataset card that leaves its frozen structure or a table without its legend.

The card's skeleton (``card.skeleton``) holds its headings and table columns, in order
(``georeset_common.skeleton``). Only generated numbers change freely between releases: a new
section, heading or column rewrites the skeleton in the same pull request, with the reason
(``python -m georeset_common.skeleton write README.md``, then this module's ``card.skeleton``).
Every table and figure also needs an intro sentence before it and an italic caption after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from georeset_common.skeleton import changes, missing_legends

SKELETON: Final = Path(__file__).with_name("card.skeleton")


class CardStructureError(RuntimeError):
    """A card leaves the frozen skeleton, or holds a table or figure without intro and caption."""


def check_folder_card(folder: Path) -> None:
    """Raise unless the folder's ``README.md``, if any, keeps the skeleton and its legends."""
    readme = folder / "README.md"
    if not readme.is_file():
        return
    card = readme.read_bytes().decode()
    unlegended = [f"no legend: {line}" for line in missing_legends(card)]
    if found := changes(card, SKELETON.read_bytes().decode()) + unlegended:
        raise CardStructureError("\n".join(found))
