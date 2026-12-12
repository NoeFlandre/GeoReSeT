"""The root card's section on the photo evals by the photos dataset's flags.

`photo-flags` scores the published photo answers again on subsets picked by the ``flags`` table of the
photos dataset and writes one JSON (`RESULTS` in this dataset). Its ``shape`` records compare the
``is_360`` Mapillary photos with the flat ones, its ``rescored`` records drop each location flag's photos
against matched controls, and its ``alone`` records score the flagged photos against matched unflagged
ones. Every F1 there is a share; the card prints points.
"""

from __future__ import annotations

from typing import Any

from georeset_corpus_assessment.card import exhibit, markdown_table
from georeset_corpus_assessment.photo_flags import LOCATION_FLAGS
from georeset_corpus_assessment.publish import PHOTO_FLAGS_FOLDER

RESULTS = f"{PHOTO_FLAGS_FOLDER}results.json"
PHOTOS = "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos"
TASKS = {"eunis": "EUNIS", "worldcover": "WorldCover"}
CAPTIONERS = {"gemma4": "Gemma", "lfm3_vl": "LFM"}
METHODS = {"llm": "LLM", "knn": "kNN"}
# The columns of the flag table: each task with each captioner.
POOLS = tuple((task, captioner) for task in TASKS for captioner in CAPTIONERS)
# The rows of the 360° table: per task, the LLM then kNN, each with both captioners.
SHAPE_ROWS = tuple(
    (task, method, captioner) for task in TASKS for method in METHODS for captioner in CAPTIONERS
)
COMPARISONS = ("raw", "class_mix", "same_cells")
FLAGS = LOCATION_FLAGS  # the rows of the flag table
MINUS = "\N{MINUS SIGN}"


def points(share: float, *, sign: bool = False) -> str:
    """A share as points with one decimal, a true minus sign, and never "-0.0"."""
    value = round(100 * share, 1) + 0.0
    text = f"{value:+.1f}" if sign and value else f"{value:.1f}"
    return text.replace("-", MINUS)


def interval(row: dict[str, Any]) -> str:
    """A gap and its interval: "+1.4 [0.1, 2.8]"."""
    return f"{points(row['gap'], sign=True)} [{points(row['gap_low'])}, {points(row['gap_high'])}]"


def _level_one(records: list[dict[str, Any]], metric: str, **match: str) -> list[dict[str, Any]]:
    """The level-1 records of `metric` whose fields hold the values in `match`."""
    wanted = {"level": 1, "metric": metric, **match}
    return [row for row in records if wanted.items() <= row.items()]


def _span(rows: list[dict[str, Any]], key: str) -> str:
    """'a' or 'a to b', the smallest and the largest `key` of `rows`."""
    values = [row[key] for row in rows]
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def shape_table(records: list[dict[str, Any]]) -> str:
    """One row per task, captioner and method: the level-1 micro F1 gap of each comparison."""
    cells = {
        (row["task"], row["captioner"], row["method"], row["comparison"]): interval(row)
        for row in _level_one(records, "micro_f1")
    }
    rows = [
        [TASKS[task], CAPTIONERS[captioner], METHODS[method]]
        + [cells.get((task, captioner, method, comparison), "") for comparison in COMPARISONS]
        for task, method, captioner in SHAPE_ROWS
    ]
    return markdown_table(["task", "captions", "method", "raw gap", "class mix gap", "same cells gap"], rows)


def alone_table(records: list[dict[str, Any]]) -> str:
    """One row per flag and one column per task and captioner: the LLM's level-1 macro F1 gap."""
    cells = {
        (row["flag"], row["task"], row["captioner"]): f"{interval(row)} ({row['flagged']:,})"
        for row in _level_one(records, "macro_f1", method="llm")
    }
    rows = [[f"`{flag}`", *(cells.get((flag, *pool), "") for pool in POOLS)] for flag in FLAGS]
    return markdown_table(
        ["flag", *(f"{TASKS[task]} {CAPTIONERS[captioner]}" for task, captioner in POOLS)], rows
    )


def largest_effect(records: list[dict[str, Any]], method: str) -> str:
    """The largest level-1 macro F1 effect of dropping one flag's photos, in points with two decimals."""
    effects = [abs(row["effect"]) for row in _level_one(records, "macro_f1", method=method)]
    return f"{100 * max(effects):.2f}"


def photo_flags_section(data: dict[str, Any]) -> str:
    """The ``## Photo flags`` section of the root card, from the JSON that `photo-flags` writes."""
    raw = {
        method: _level_one(data["shape"], "micro_f1", comparison="raw", method=method) for method in METHODS
    }
    share = data["mapillary_360"] / data["mapillary_photos"]
    k = data["knn_k"]
    shape = exhibit(
        "**360° and flat photos.** The photo answers re-scored on the Mapillary photos only: "
        f"{data['mapillary_360']:,} of the {data['mapillary_photos']:,} are flagged `is_360` ({share:.1%}) "
        f"and the rest flat. Level-1 micro F1 in %, gap = 360 {MINUS} flat with its 95% bootstrap interval "
        f"(1,000 resamples, each group resampled on its own); kNN at k = {k}. *Class mix* reweights the flat "
        "photos to the 360s' mix of gold classes; *same cells* keeps only the H3 cells (resolution 5) that "
        "hold both kinds, which the WorldCover samples never do.",
        shape_table(data["shape"]),
        f"one row per task, captioner and method; level-1 micro F1 gaps (360 {MINUS} flat) in percentage "
        "points, with their 95% bootstrap intervals in brackets; blank where no H3 cell holds both kinds.",
    )
    llm, knn = (largest_effect(data["rescored"], method) for method in METHODS)
    alone = exhibit(
        "**Location flags.** Dropping the photos of any one flag moves level-1 macro F1 by at most "
        f"{llm} points (LLM) and {knn} points (kNN at k = {k}), against dropping as many photos of the same "
        "platform and gold classes. The flagged photos on their own, against unflagged photos of the same "
        "platform and gold classes, in level-1 macro F1 points with 95% bootstrap intervals (LLM; flagged "
        "photos per sample in parentheses):",
        alone_table(data["alone"]),
        "one row per flag and one column per eval and captioner; level-1 macro F1 of the flagged photos "
        "minus that of unflagged photos of the same platform and gold classes, in points, with its 95% "
        "bootstrap interval in brackets, then the flagged photos per sample in parentheses.",
    )
    parts = [
        "## Photo flags",
        (
            f"Do the photos that the [photos dataset]({PHOTOS}) flags score differently? The published "
            "photo answers (both captioners, EUNIS and WorldCover; the LLM's and kNN's) scored again on "
            "subsets picked by its `flags` table. Nothing is answered or searched again."
        ),
        shape,
        (
            f"The LLM samples hold {_span(raw['llm'], 'photos_360')} 360s against "
            f"{_span(raw['llm'], 'photos_flat')} flat photos; the kNN test sets only "
            f"{_span(raw['knn'], 'photos_360')} 360s, hence their wider intervals."
        ),
        alone,
        (
            "From the `photo-flags` command, run on Assessment revision "
            f"`{data['assessment_revision'][:7]}` and the photos dataset revision "
            f"`{data['photos_revision'][:7]}`. Every comparison, at every level and for micro and macro F1, "
            f"is in [`{RESULTS}`]({RESULTS})."
        ),
    ]
    return "\n\n".join(parts) + "\n\n"
