"""The card's two sections on the Assessment photo evals, from dataset/assessment_flags.json.

That file is written by the Assessment package (``georeset-assess photo-flags``): the published photo
predictions of GeoReSeT Corpus Assessment, scored again on this dataset's ``flags`` table. Its
``shape`` records compare the ``is_360`` Mapillary photos with the flat ones, its ``rescored``
records drop each location flag's photos against matched controls, and its ``alone`` records score the
flagged photos against matched unflagged ones. Every F1 there is a share; the card prints points.
"""

from __future__ import annotations

from typing import Any

from georeset_photos import layout, markdown

TASKS = {"eunis": "EUNIS", "worldcover": "WorldCover"}
CAPTIONERS = {layout.GEMMA: "Gemma", layout.LFM: "LFM"}
METHODS = {"llm": "LLM", "knn": "kNN"}
# The columns of the flag table: each task with each captioner.
POOLS = tuple((task, captioner) for task in TASKS for captioner in CAPTIONERS)
# The rows of the 360° table: per task, the LLM then kNN, each with both captioners.
SHAPE_ROWS = tuple(
    (task, method, captioner) for task in TASKS for method in METHODS for captioner in CAPTIONERS
)
COMPARISONS = ("raw", "class_mix", "same_cells")
# The location flags, in the order of the card's flag table.
FLAGS = (
    "bad_location",
    "coarse_location",
    "stacked_location",
    "at_sea",
    "aircraft_view",
    "not_photo",
    "bad_timestamp",
)
MINUS = "\u2212"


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
    headers = ["task", "captions", "method", "raw gap", "class mix gap", "same cells gap"]
    return markdown.table(headers, rows, {3, 4, 5})


def alone_table(records: list[dict[str, Any]]) -> str:
    """One row per flag and one column per task and captioner: the LLM's level-1 macro F1 gap."""
    cells = {
        (row["flag"], row["task"], row["captioner"]): f"{interval(row)} ({row['flagged']:,})"
        for row in _level_one(records, "macro_f1", method="llm")
    }
    rows = [[f"`{flag}`", *(cells.get((flag, *pool), "") for pool in POOLS)] for flag in FLAGS]
    headers = ["flag", *(f"{TASKS[task]} {CAPTIONERS[captioner]}" for task, captioner in POOLS)]
    return markdown.table(headers, rows)


def largest_effect(records: list[dict[str, Any]], method: str) -> str:
    """The largest level-1 macro F1 effect of dropping one flag's photos, in points with two decimals."""
    effects = [abs(row["effect"]) for row in _level_one(records, "macro_f1", method=method)]
    return f"{100 * max(effects):.2f}"


def placeholders(data: dict[str, Any] | None) -> dict[str, str]:
    """The template placeholders of both sections; none without the file."""
    if data is None:
        return {}
    by_method = {
        method: _level_one(data["shape"], "micro_f1", comparison="raw", method=method) for method in METHODS
    }
    return {
        "evals_mapillary_photos": f"{data['mapillary_photos']:,}",
        "evals_mapillary_360": f"{data['mapillary_360']:,}",
        "evals_mapillary_360_share": f"{data['mapillary_360'] / data['mapillary_photos']:.1%}",
        "evals_knn_k": str(data["knn_k"]),
        "evals_llm_360": _span(by_method["llm"], "photos_360"),
        "evals_llm_flat": _span(by_method["llm"], "photos_flat"),
        "evals_knn_360": _span(by_method["knn"], "photos_360"),
        "evals_shape_table": shape_table(data["shape"]),
        "evals_alone_table": alone_table(data["alone"]),
        "evals_llm_effect": largest_effect(data["rescored"], "llm"),
        "evals_knn_effect": largest_effect(data["rescored"], "knn"),
        "evals_assessment_revision": data["assessment_revision"][:7],
        "evals_photos_revision": data["photos_revision"][:7],
    }
