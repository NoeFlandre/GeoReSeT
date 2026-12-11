"""The noise-filter audit: its files in each pool folder and its section of the root card."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.filters import FILTERS

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

# Each sentence pool's folder holds the audit in this subfolder.
FILTERS_DIR = "filters"
RESCORED = f"{FILTERS_DIR}/rescored.parquet"
RERUN = f"{FILTERS_DIR}/rerun.parquet"
REMOVED = f"{FILTERS_DIR}/removed.parquet"
EXAMPLES = f"{FILTERS_DIR}/examples.parquet"
# The sentence pools the audit covers: as written, labelled relevant or not, by either round.
POOLS = tuple(
    f"{task}/sentences/{landuse}/{labeller}"
    for task in ("eunis", "worldcover")
    for landuse in ("yes", "no")
    for labeller in settings.ROUND_FOLDERS.values()
)
# The pools the card shows, one table each; the files hold every pool.
SHOWN = ("eunis/sentences/yes/lfm25", "worldcover/sentences/yes/lfm25")
SIGNIFICANCE = 0.05
_EVALS = {"eunis": "EUNIS", "worldcover": "WorldCover"}
_LABELLERS = {folder: settings.LABELLER_NAMES[name] for name, folder in settings.ROUND_FOLDERS.items()}
# The columns of each card table: which file, which method.
_COLUMNS = (
    ("LLM, change", "rescored", "model", "change"),
    ("LLM, effect", "rescored", "model", "effect"),
    ("kNN, effect", "rerun", "knn", "effect"),
    ("Place kNN, effect", "rerun", "knn_places", "effect"),
)
# Every effect the card counts and lists: which file, which method, how the list names it.
_EFFECTS = (
    ("rescored", "model", "LLM"),
    ("rescored", "knn", "kNN, rescored"),
    ("rerun", "knn", "kNN, searched again"),
    ("rerun", "knn_places", "Place kNN, searched again"),
)
_INTRO = (
    "Would dropping some sentences make the corpus say more about the land? Each candidate filter flags "
    "sentences; nothing is removed from the corpus, and the audit chooses no filter. A filter is tested by "
    "scoring the published answers without its sentences (the LLM, and the nearest neighbours on their test "
    "sentences), and by searching the nearest neighbours again with its sentences out of the pool, per "
    "sentence and per place. It is compared with controls that drop as many sentences: at random, and in "
    "the same number per source and level-1 gold class (*matched*), so the mix stays the filter's."
)
_READING = (
    "Level-1 macro F1, in points (hundredths of F1). *Change*: the filter against the unfiltered sample. "
    "*Effect*: the filter against the mean of its matched controls, the part of the change that the size "
    "and mix of the drop do not explain. Brackets hold the 95% paired bootstrap interval; **bold** marks "
    "p < 0.05 after a Holm correction over the filters. The share flagged is that of the LLM sample. kNN "
    "searches again on test sentences no filter flags; place kNN on the test places that keep a sentence in "
    "every arm."
)
_POWER = (
    "Searching again takes one search per arm, so each filter has 10 control draws of each kind there "
    "against 1,000 in rescoring: only a large effect can be significant."
)
_POOL_CAPTION = (
    "*Table: one row per filter; 'Flagged' is the share of the LLM sample's sentences it flags; each "
    "other cell is a change of level-1 macro F1 in points, with its 95% paired bootstrap interval in "
    "brackets, bold where significant after Holm; pending where the arm has not run yet.*"
)
_EFFECTS_CAPTION = (
    "*Table: one row per significant effect, in the order of the filters; level-1 macro F1 in points, "
    "with its 95% paired bootstrap interval in brackets.*"
)
_FILES = (
    "Every pool, level and metric is in each sentence pool's `filters/` folder: `rescored.parquet` (the "
    "published answers without each filter's sentences), `rerun.parquet` (the nearest neighbours searched "
    "again), `removed.parquet` (sentences flagged, per source) and `examples.parquet` (flagged sentences to "
    "read)."
)


@dataclass(frozen=True)
class PoolFilters:
    """One pool's audit tables; ``rerun`` is missing until its search has run."""

    rescored: pl.DataFrame
    removed: pl.DataFrame
    rerun: pl.DataFrame | None


def read_pool_filters(folder: Path) -> PoolFilters | None:
    """Return the audit tables of a downloaded pool folder, or None if it has none."""
    if not (folder / RESCORED).exists():
        return None
    rerun = folder / RERUN
    return PoolFilters(
        pl.read_parquet(folder / RESCORED),
        pl.read_parquet(folder / REMOVED),
        pl.read_parquet(rerun) if rerun.exists() else None,
    )


def filters_configs(files: Collection[str]) -> str:
    """Return the card's dataset configs of the audit tables, one per eval and table that exists.

    ``files`` are the dataset's files; a config is listed only once its files are there.
    """
    lines = []
    for task in _EVALS:
        for table in (RESCORED, RERUN):
            pattern = f"{task}/sentences/*/*/{table}"
            if any(fnmatch.fnmatch(path, pattern) for path in files):
                name = f"filters_{task}_{table.removeprefix(FILTERS_DIR + '/').removesuffix('.parquet')}"
                lines.append(f"- config_name: {name}\n  data_files: {pattern}\n")
    return "".join(lines)


def filters_section(pools: Mapping[str, PoolFilters]) -> str:
    """Return the card section of the audit: one table per shown pool that has results."""
    tables = [_pool_table(name, pools[name]) for name in SHOWN if name in pools]
    parts = ["## Noise filters", _INTRO, _READING, *tables, _significant(pools), _POWER, _FILES]
    return "\n\n".join(parts) + "\n\n"


def _significant(pools: Mapping[str, PoolFilters]) -> str:
    """Return the count of significant level-1 macro F1 effects over every pool, and their list."""
    effects = _all_effects(pools)
    shown = [effect for effect in effects if effect[2]["p_holm"] < SIGNIFICANCE]
    plural = "pool" if len(pools) == 1 else "pools"
    count = (
        f"**Every pool.** Of the {len(effects)} level-1 macro F1 effects in {len(pools)} {plural}, "
        f"{len(shown)} are significant after Holm; the rest are within the spread of the matched controls."
    )
    return f"{count}\n\n{_effects_table(shown)}\n\n{_EFFECTS_CAPTION}" if shown else count


def _all_effects(pools: Mapping[str, PoolFilters]) -> list[tuple[str, str, dict[str, Any]]]:
    return [effect for name in POOLS if name in pools for effect in _pool_effects(name, pools[name])]


def _effects_table(effects: list[tuple[str, str, dict[str, Any]]]) -> str:
    """Return the effects as a table, in the order of the filters."""
    order = list(FILTERS)
    rows = sorted(effects, key=lambda effect: order.index(effect[2]["filter"]))
    lines = ["| Filter | Pool | Eval | Effect |", "|---|---|---|---:|"]
    lines += [
        f"| `{row['filter']}` | {_pool_name(name)} | {label} | {_value(row, 'effect')} |"
        for name, label, row in rows
    ]
    return "\n".join(lines)


def _pool_effects(name: str, pool: PoolFilters) -> list[tuple[str, str, dict[str, Any]]]:
    """Return a pool's level-1 macro F1 effects, each with the pool and the eval's label."""
    effects = []
    for file, method, label in _EFFECTS:
        table = pool.rescored if file == "rescored" else pool.rerun
        if table is not None:
            rows = _level_one(table).filter(pl.col("method") == method).iter_rows(named=True)
            effects += [(name, label, row) for row in rows]
    return effects


def _pool_name(name: str) -> str:
    task, _, landuse, labeller = name.split("/")
    relevance = "relevant" if landuse == "yes" else "not relevant"
    return f"{_EVALS[task]}, {relevance}, {_LABELLERS[labeller]}"


def _level_one(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(pl.col("level") == 1, pl.col("metric") == "macro_f1")


def _pool_table(name: str, pool: PoolFilters) -> str:
    task, _, landuse, labeller = name.split("/")
    relevance = "relevant" if landuse == "yes" else "not relevant"
    title = f"**{_EVALS[task]}, sentences labelled {relevance} by {_LABELLERS[labeller]}**"
    header = ["Filter", "What it flags", "Flagged", *(column for column, *_ in _COLUMNS)]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]
    flagged = _flagged_shares(pool.removed)
    tables = {"rescored": pool.rescored, "rerun": pool.rerun}
    for filter_name, description in FILTERS.items():
        cells = [_cell(tables[file], method, filter_name, column) for _, file, method, column in _COLUMNS]
        lines.append(
            f"| `{filter_name}` | {description} | {flagged[filter_name]:.1%} | " + " | ".join(cells) + " |"
        )
    return f"{title}\n\n" + "\n".join(lines) + f"\n\n{_POOL_CAPTION}"


def _flagged_shares(removed: pl.DataFrame) -> dict[str, float]:
    totals = removed.group_by("filter").agg(pl.col("removed").sum(), pl.col("sentences").sum())
    return {row["filter"]: row["removed"] / row["sentences"] for row in totals.iter_rows(named=True)}


def _cell(table: pl.DataFrame | None, method: str, filter_name: str, column: str) -> str:
    """Return one table cell: the level-1 macro F1 value in points, its interval, bold if significant."""
    if table is None:
        return "pending"
    row = (
        _level_one(table)
        .filter(pl.col("method") == method, pl.col("filter") == filter_name)
        .row(0, named=True)
    )
    return _value(row, column)


def _value(row: dict[str, Any], column: str) -> str:
    """Return a value in points with its interval, bold if it is a significant effect."""
    value = f"{100 * row[column]:+.2f}"
    if column == "effect" and row["p_holm"] < SIGNIFICANCE:
        value = f"**{value}**"
    return f"{value} [{100 * row[f'{column}_low']:+.2f}, {100 * row[f'{column}_high']:+.2f}]"
