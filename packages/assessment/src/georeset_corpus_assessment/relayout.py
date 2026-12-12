"""The one-off move of the published dataset to one subfolder per method in each pool folder.

Each pool folder's language-model files go to ``llm/``, the location-only tests from ``knn_geo/`` and
``knn_places_geo/`` to ``location/`` and ``location_places/``, and the slices (``breakdown/``,
``filters/``, ``landscape/``, ``shared/``) under ``analyses/``; the root card's figures go under
``assets/`` (``landscape/``, ``quality/``) and the example photos, which the photos dataset shows,
are dropped. ``operations`` copies every file to its new path and deletes the old one, and rewrites
the paths the cards name, so ``refresh-card`` then renders them on the new layout. Nothing is
recomputed. To be removed once the move is merged.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

from georeset_corpus_assessment.landscape import LANDSCAPE_CLASSES_FIGURE, LANDSCAPE_FIGURE
from georeset_corpus_assessment.layout import (
    ANALYSES_DIR,
    GEO_DIR,
    GEO_PLACES_DIR,
    LANGUAGES,
    LLM_DIR,
    METRICS,
    PREDICTIONS,
)
from georeset_corpus_assessment.publish import QUALITY_FIGURES, QUALITY_FOLDER

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from huggingface_hub.hf_api import CommitOperation

# Where each file of a pool folder moves, by its path in the folder.
FILE_MOVES = {name: f"{LLM_DIR}/{name}" for name in (PREDICTIONS, METRICS, LANGUAGES)}
FOLDER_MOVES = {
    "knn_geo": GEO_DIR,
    "knn_places_geo": GEO_PLACES_DIR,
    **{name: f"{ANALYSES_DIR}/{name}" for name in ("breakdown", "filters", "landscape", "shared")},
}
_QUALITY = ("corpus_length", "corpus_language_confidence", "captions_length", "captions_lexical_diversity")
ROOT_MOVES = {
    "assets/landscape.png": LANDSCAPE_FIGURE,
    "assets/landscape_classes.png": LANDSCAPE_CLASSES_FIGURE,
    **{f"{QUALITY_FOLDER}{name}.png": f"{QUALITY_FIGURES}{name}.png" for name in _QUALITY},
}
DROPPED = ("assets/landscape_examples.jpg", "assets/landscape_examples.csv")
_POOL = re.compile(r"^((?:eunis|worldcover)/(?:sentences/[^/]+|photos)/[^/]+)/(.+)$")
# A folder a card names in backticks or after a pool path (`filters/`, `<pool>/knn_geo/...`), not yet moved.
_FOLDER = re.compile(rf"(?<=[`/])(?<!assets/)(?<!{ANALYSES_DIR}/)({'|'.join(FOLDER_MOVES)})/")
# The language model's files a card names on their own: every other method's sit in their folder.
_LLM_FILE = re.compile(
    rf"(?:(?<=all in )|(?<=are in )|(?<=folder's ))`({re.escape(LANGUAGES)}|{re.escape(METRICS)})`"
)
# The file list a folder card gave under its nearest-neighbour tables, now in its file table.
_FILE_LINE = re.compile(r"^Files: `knn[^\n]*\n\n?", re.MULTILINE)


def new_path(path: str) -> str:
    """Where a file of the dataset moves; a file that stays keeps its path."""
    match = _POOL.match(path)
    if match is None:
        return ROOT_MOVES.get(path, path)
    pool, inner = match.groups()
    return f"{pool}/{_inner_path(inner)}"


def _inner_path(inner: str) -> str:
    """Where a file moves inside its pool folder."""
    folder, _, rest = inner.partition("/")
    if rest and folder in FOLDER_MOVES:
        return f"{FOLDER_MOVES[folder]}/{rest}"
    return FILE_MOVES.get(inner, inner)


def text(card: str) -> str:
    """A card with the new paths of the folders and files it names."""
    card = _FOLDER.sub(lambda match: f"{FOLDER_MOVES[match[1]]}/", card)
    card = _LLM_FILE.sub(lambda match: f"`{LLM_DIR}/{match[1]}`", card)
    return _FILE_LINE.sub("", card)


def operations(files: Sequence[str], read: Callable[[str], str]) -> list[CommitOperation]:
    """Return the move of ``files`` (the dataset's file list), in one commit.

    Every moved file is copied to its new path and deleted at its old one, the dropped files are
    deleted, and every card (``read`` gives its text) is rewritten to the new paths.
    """
    moved = _moves(sorted(files))
    return [
        *(CommitOperationCopy(old, new) for old, new in moved.items()),
        *(CommitOperationDelete(path) for path in [*moved, *sorted(set(DROPPED) & set(files))]),
        *_cards(sorted(files), read),
    ]


def _moves(files: Sequence[str]) -> dict[str, str]:
    """Return each file of ``files`` that moves, with its new path."""
    return {path: new_path(path) for path in files if new_path(path) != path}


def _cards(files: Sequence[str], read: Callable[[str], str]) -> list[CommitOperationAdd]:
    """Return every card of ``files`` whose text names old paths, rewritten."""
    texts = {path: read(path) for path in files if path.endswith("README.md")}
    return [
        CommitOperationAdd(path, text(card).encode("utf-8"))
        for path, card in texts.items()
        if text(card) != card
    ]
