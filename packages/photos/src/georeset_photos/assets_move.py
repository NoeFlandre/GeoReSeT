"""One-off move of the card's figures to one folder per kind of figure (``layout.ASSET_PATHS``, GeoReSeT#311).

Up to v4.1 every figure sat flat in ``assets/``. Each is copied on the Hub to its new path and the old one is
deleted, in one commit to a pull request; the caption PCA reports (``.json``), which no card or tool reads,
are deleted. Remove this module once the move is merged.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from georeset_common.log import say

from georeset_photos import hub, layout

if TYPE_CHECKING:
    from georeset_photos.hub import HubApi

# (old name in assets/, its new path): every flat figure up to v4.1.
_MOVES = (
    (re.compile(r"^assets/photos_counts_(?P<source>\w+)\.png$"), layout.PHOTO_COUNTS),
    (re.compile(r"^assets/photos_pca_(?P<source>\w+)\.png$"), layout.PHOTO_PCA),
    (re.compile(r"^assets/captions_(?P<model>gemma4|lfm3_vl)_pca_(?P<source>\w+)\.png$"), layout.CAPTION_PCA),
    (re.compile(r"^assets/scores_landscape_(?P<source>\w+)\.jpg$"), layout.LANDSCAPE_MOSAIC),
    (re.compile(r"^assets/caption_similarity_histogram\.png$"), layout.CAPTION_AGREEMENT_HISTOGRAM),
    (re.compile(r"^assets/caption_similarity_map\.png$"), layout.CAPTION_AGREEMENT_MAP),
)
_REPORT = re.compile(r"^assets/captions_(gemma4|lfm3_vl)_pca_\w+\.json$")


def moves(files: list[str]) -> list[tuple[str, str]]:
    """(old, new) of every flat figure among `files`."""
    return [
        (path, new.format(**match.groupdict()))
        for path in files
        for pattern, new in _MOVES
        if (match := pattern.match(path))
    ]


def reports(files: list[str]) -> list[str]:
    """The caption PCA reports among `files`: deleted, not moved."""
    return [path for path in files if _REPORT.match(path)]


def main(*, pr: str) -> None:  # pragma: no cover
    """Move the figures of the dataset's main into the pull request `pr` (refs/pr/N), in one commit."""
    api: HubApi = hub.connect()[0]
    files = api.list_repo_files(hub.REPO, repo_type="dataset", revision=pr)
    pairs, dropped = moves(files), reports(files)
    message = "assets/: one folder per kind of figure (GeoReSeT#311)"
    hub.move(api, pairs, message, deletes=dropped, revision=pr)
    say({"moved": len(pairs), "deleted": len(dropped)})
