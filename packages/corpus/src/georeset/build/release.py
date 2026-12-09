"""A published release of the corpus: its repository and its folders."""

import os
from pathlib import Path

from georeset import hub

REPO = "NoeFlandre/GeoReSeT-Corpus"
TRACKIO_PROJECT = "GeoReSeT-Corpus"  # the Trackio project of the GPU workers (georeset_common.tracking)
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/corpus"
# Set by scripts/g5k/image.sh in a Grid'5000 job: the container image it ran from, pinned to its digest.
IMAGE_ENV = "GEORESET_IMAGE"
EXPLORER_SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"  # the Space to map and search the corpus
CORPUS_FOLDERS = ("data", "polygons")


def code_reference() -> str:
    """The card's link to the code, with the container image the job ran from when it ran in one."""
    image = os.environ.get(IMAGE_ENV)
    return f"{CODE_URL}, run from the container image `{image}`" if image else CODE_URL


def fetch_corpus(repo: str, rev: hub.Revision, out: Path, work: Path) -> None:
    """Copy the corpus files of ``repo`` at ``rev`` into ``out``, and its card into ``work/corpus/``."""
    hub.snapshot(repo, rev, out, [f"{folder}/*" for folder in CORPUS_FOLDERS])
    hub.download(repo, "README.md", rev, work / "corpus")
