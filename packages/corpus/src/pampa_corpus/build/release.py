"""A published release of the corpus: its repository and its folders."""

from pathlib import Path

from pampa_corpus import hub

REPO = "NoeFlandre/GeoReSeT-Corpus"
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/corpus"  # the card's link (bare)
EXPLORER_SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"  # the Space to map and search the corpus
CORPUS_FOLDERS = ("data", "polygons")


def fetch_corpus(repo: str, rev: hub.Revision, out: Path, work: Path) -> None:
    """Copy the corpus files of ``repo`` at ``rev`` into ``out``, and its card into ``work/corpus/``."""
    hub.snapshot(repo, rev, out, [f"{folder}/*" for folder in CORPUS_FOLDERS])
    hub.download(repo, "README.md", rev, work / "corpus")
