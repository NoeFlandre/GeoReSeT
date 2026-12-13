"""Where the files of one pool folder sit, on the Hub and in a local run, and what each holds.

A pool folder (``eunis/sentences/yes/lfm25/``, ``worldcover/photos/gemma4/``, ...) holds its card and
record at the top, then one subfolder per method that answers its texts, each with the same files
(``predictions.parquet``, ``metrics.parquet``, a ``summary.json`` where the method records one),
then ``analyses/`` (the slices computed on the published answers) and ``assets/`` (the folder card's
maps)::

    README.md, summary.json
    llm/              the language model, zero-shot
    knn/              nearest neighbours per text, by text embedding
    knn_places/       nearest neighbours per place (sentence pools)
    location/         nearest neighbours per text, by location only
    location_places/  nearest neighbours per place, by location only
    analyses/         breakdown/, filters/, landscape/, shared/, balanced/
    assets/           the folder card's maps

``FILES`` says what every file holds and ``files_section`` lists a folder's files with it, for the
cards a run writes; ``FOLDERS`` says what every subfolder holds, for the short cards on the Hub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

# Each method folder's answers and scores.
PREDICTIONS = "predictions.parquet"
METRICS = "metrics.parquet"
SUMMARY = "summary.json"
LANGUAGES = "languages.parquet"  # scores per source language, for the translated pools
LLM_DIR = "llm"
KNN_DIR = "knn"
PLACES_DIR = "knn_places"
GEO_DIR = "location"
GEO_PLACES_DIR = "location_places"
LLM_PREDICTIONS = f"{LLM_DIR}/{PREDICTIONS}"
LLM_METRICS = f"{LLM_DIR}/{METRICS}"
LLM_LANGUAGES = f"{LLM_DIR}/{LANGUAGES}"
LLM_HELD_OUT = f"{LLM_DIR}/held_out.parquet"
ANALYSES_DIR = "analyses"
BREAKDOWN_DIR = f"{ANALYSES_DIR}/breakdown"
FILTERS_DIR = f"{ANALYSES_DIR}/filters"
LANDSCAPE_DIR = f"{ANALYSES_DIR}/landscape"
SHARED_DIR = f"{ANALYSES_DIR}/shared"
BALANCED = f"{ANALYSES_DIR}/balanced/metrics.parquet"
MAP = "assets/worldmap.png"
KNN_MAP = "assets/knn_split.png"
POLYGON_MAP = "assets/polygons.png"

# What each file of a pool folder holds, in the order a folder card lists them.
FILES = {
    "README.md": "This card.",
    SUMMARY: "The pool's record: its eval, texts, labeller or captioner, sizes and source revision.",
    LLM_PREDICTIONS: "The language model's answer to every text, in sampling order.",
    LLM_METRICS: "Its micro and macro F1 with 95% intervals, per sample size and level, and the baseline.",
    LLM_LANGUAGES: "Its scores per source language.",
    LLM_HELD_OUT: "Its scores on the nearest neighbours' test texts alone, per level, with their baseline.",
    f"{KNN_DIR}/{PREDICTIONS}": "The classes of every test text, per k.",
    f"{KNN_DIR}/{METRICS}": "Their scores, per k and level, with the baseline.",
    f"{KNN_DIR}/{LANGUAGES}": "Their scores per source language.",
    f"{KNN_DIR}/neighbours.parquet": "The nearest neighbours of each test text, with their similarity.",
    f"{KNN_DIR}/regions.parquet": "Each H3 region (resolution 2) and whether it is a test region.",
    f"{PLACES_DIR}/{PREDICTIONS}": "The classes of every test place, per k, with its number of texts.",
    f"{PLACES_DIR}/{METRICS}": "Their scores, per k, level and place size.",
    f"{GEO_DIR}/{PREDICTIONS}": "The classes of the training texts closest on the map, per test text and k.",
    f"{GEO_DIR}/{METRICS}": "Their scores, per k and level.",
    f"{GEO_DIR}/{SUMMARY}": "The test's record: texts, k and the median distance to the closest text.",
    f"{GEO_DIR}/gap.parquet": "Nearest neighbours by text minus by location, with its paired interval.",
    f"{GEO_PLACES_DIR}/{PREDICTIONS}": "The same per place.",
    f"{GEO_PLACES_DIR}/{METRICS}": "Their scores, per k and level.",
    f"{GEO_PLACES_DIR}/{SUMMARY}": "The test's record.",
    f"{GEO_PLACES_DIR}/gap.parquet": "Nearest neighbours by text minus by location, per place.",
    f"{BREAKDOWN_DIR}/by_source.parquet": "Scores per source of the texts, per method.",
    f"{BREAKDOWN_DIR}/gold_labels.parquet": "How many texts hold each true class.",
    f"{FILTERS_DIR}/rescored.parquet": "The published answers scored without each noise filter's texts.",
    f"{FILTERS_DIR}/rerun.parquet": "The nearest neighbours searched again without each filter's texts.",
    f"{FILTERS_DIR}/removed.parquet": "The texts each filter flags, per source.",
    f"{FILTERS_DIR}/examples.parquet": "Flagged texts to read.",
    f"{LANDSCAPE_DIR}/{METRICS}": "Scores per tenth and third of the photos' landscape score.",
    f"{LANDSCAPE_DIR}/gold_labels.parquet": "The class mix of each tenth and third.",
    f"{LANDSCAPE_DIR}/classes.parquet": "Each true class's precision, recall and F1 per tenth and third.",
    f"{SHARED_DIR}/{METRICS}": "Scores on the texts this sample shares with the other labeller's.",
    BALANCED: "Level-1 scores against the paired group, on the cells both hold, at one class mix.",
    MAP: "The sampled texts per H3 cell.",
    POLYGON_MAP: "The places (polygons) of the sample.",
    KNN_MAP: "The regions the nearest neighbours learn from and are tested on.",
}

# What each subfolder of a pool folder holds, in the order a folder's short card lists them.
FOLDERS = {
    SUMMARY: "The pool's record, with its texts, labeller or captioner, sizes and source revision.",
    f"{LLM_DIR}/": "The language model's answer to every text, and its scores.",
    f"{KNN_DIR}/": "Nearest neighbours by text embedding, with the test regions and the scores.",
    f"{PLACES_DIR}/": "The same per place, with all the sentences of a polygon pooled.",
    f"{GEO_DIR}/": "Nearest neighbours by location only, and their gap to the text.",
    f"{GEO_PLACES_DIR}/": "The same per place.",
    f"{BREAKDOWN_DIR}/": "Scores per text source, and how many texts hold each true class.",
    f"{FILTERS_DIR}/": "Scores without the texts each noise filter flags.",
    f"{LANDSCAPE_DIR}/": "Scores per landscape score of the photos.",
    f"{SHARED_DIR}/": "Scores on the sentences that both labellers kept.",
    f"{ANALYSES_DIR}/balanced/": "Scores against the paired group, on shared cells at one class mix.",
    "assets/": "Maps of the sample and of the test regions.",
}


def files_section(paths: Iterable[str], columns: str = "") -> str:
    """Return a folder card's ``## Files`` section: each of ``paths`` (in the folder) and what it holds.

    Paths are listed in ``FILES`` order; one ``FILES`` does not know is listed last, undescribed.
    ``columns``, a table of the language model's answer columns, follows when given.
    """
    present = set(paths)
    ordered = [path for path in FILES if path in present] + sorted(present - set(FILES))
    rows = [f"| `{path}` | {FILES.get(path, '')} |" for path in ordered]
    table = "\n".join(["| File | What it holds |", "|---|---|", *rows])
    section = (
        "## Files\n\nOne subfolder per method, each with its answers and scores, then the analyses and "
        f"maps:\n\n{table}\n\n*Table: one row per file of this folder, with what it holds.*\n"
    )
    if not columns:
        return section
    return (
        f"{section}\nThe columns of `{LLM_PREDICTIONS}`:\n\n{columns}\n\n"
        "*Table: one row per column of the language model's answers.*\n"
    )
