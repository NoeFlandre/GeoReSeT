"""A published release of the corpus: its repository, its folders, and the pins its card keeps."""

import json
import os
import re
from pathlib import Path

from georeset import hub

REPO = "NoeFlandre/GeoReSeT-Corpus"
TRACKIO_PROJECT = "GeoReSeT-Corpus"  # the Trackio project of the GPU workers (georeset_common.tracking)
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT-Corpus"
# Set by scripts/g5k/image.sh in a Grid'5000 job: the container image it ran from, pinned to its digest.
IMAGE_ENV = "GEORESET_IMAGE"
EXPLORER_SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"  # the Space to map and search the corpus
CORPUS_FOLDERS = ("data", "unlabelled", "polygons")
_PINNED = re.compile(r"huggingface\.co/datasets/([\w.-]+/[\w.-]+)/tree/([0-9a-f]{40})")


def code_reference() -> str:
    """The card's link to the code, with the container image the job ran from when it ran in one."""
    image = os.environ.get(IMAGE_ENV)
    return f"{CODE_URL}, run from the container image `{image}`" if image else CODE_URL


def card_revisions(card: str) -> dict[str, str]:
    """The upstream ``repo -> commit`` pins listed in a published card."""
    return dict(_PINNED.findall(card))


def fetch_corpus(repo: str, rev: hub.Revision, out: Path, work: Path) -> None:
    """Copy the corpus files of ``repo`` at ``rev`` into ``out``; keep its upstream pins for the card."""
    hub.snapshot(repo, rev, out, [f"{folder}/*" for folder in CORPUS_FOLDERS])
    card = hub.download(repo, "README.md", rev, work / "corpus").read_text()
    work.mkdir(parents=True, exist_ok=True)  # pragma: no mutate (idempotent setup)
    (work / "revisions.json").write_text(json.dumps(card_revisions(card), indent=2))
