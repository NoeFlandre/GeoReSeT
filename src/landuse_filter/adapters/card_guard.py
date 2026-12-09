"""Refuse a published card that leaves its frozen structure, or a table or figure without legend.

Each ``-landuse`` dataset commits the skeleton of its card, its headings and table header rows, in
``data/card_skeletons/`` (``georeset_common.skeleton``). Every upload of ``README.md`` to one of
them goes through :func:`check_card`, so a structural change to a card needs a deliberate update of
its snapshot, from ``src/landuse_filter/data/``::

    python -m georeset_common.skeleton write README.md card_skeletons/<dataset>-landuse.skeleton

The live cards also carry hand-written audit sections (GPU breakdown, scheduler-reserved GPU-hours)
that :func:`landuse_filter.application.card.render_card` does not write, so the lock refuses a card
regenerated without them rather than letting it drop them.
"""

from pathlib import Path

from georeset_common.skeleton import changes, missing_legends

CARD_PATH = "README.md"
_SKELETON_DIR = Path(__file__).parents[1] / "data" / "card_skeletons"
SKELETONS = {f"NoeFlandre/{path.stem}": path for path in sorted(_SKELETON_DIR.glob("*.skeleton"))}


class CardStructureError(ValueError):
    """A card changed structure without a snapshot update, or lacks a legend."""


def check_card(repo_id: str, card: str) -> None:
    """Raise :class:`CardStructureError` when ``card`` breaks the lock of ``repo_id``'s card.

    Repositories without a snapshot, such as test namespaces, are not locked.
    """
    skeleton = SKELETONS.get(repo_id)
    if skeleton is None:
        return
    problems = changes(card, skeleton.read_bytes().decode())
    problems += [f"no legend: {line}" for line in missing_legends(card)]
    if problems:
        raise CardStructureError(f"The {repo_id} card breaks its lock:\n" + "\n".join(problems))
