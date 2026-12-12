"""Data contracts: what every Parquet file of a run must hold before any of it is pushed to the Hub.

Each file is a table (``llm/predictions.parquet``, ``llm/metrics.parquet``, ``knn/neighbours.parquet``,
...) whose values must keep the rules of the columns it has: an answer counted once (one row per ``id``,
and per ``k`` for the KNN), identifiers and places present, coordinates on the globe, and every score a
share between 0 and 1, with the ends of its interval in order. A column without a rule is free, so the
same contract checks every file of every pool.

``enforce`` runs before the publish commit is made, so a run that wrote broken results fails loudly
instead of publishing them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

NOT_NULL = ("id", "position", "cell", "lat", "lon")
ON_THE_GLOBE = {"lat": 90, "lon": 180}  # the bound of each coordinate, either side of zero
KEY = ("id", "k")  # an answer is counted once: one row per id, and per k for the KNN
# Shares between 0 and 1. The F1 scores come with a bootstrap interval (``<score>_low`` to ``<score>_high``),
# which a macro F1 may lie outside of (its resamples lean one way), but whose ends are in order.
SHARES = ("share", "share_of_texts", "precision", "recall", "f1")
SCORES = ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")


# Each rule: the columns it needs, what breaks it, and the count of the rows that do (from the first column).
RULES: tuple[tuple[tuple[str, ...], str, Callable[[pl.Expr], pl.Expr]], ...] = (
    *(((name,), "null", pl.Expr.null_count) for name in NOT_NULL),
    *(
        ((name,), f"outside [-{bound}, {bound}]", lambda c, bound=bound: (c.abs() > bound).sum())
        for name, bound in ON_THE_GLOBE.items()
    ),
    *(((name,), "outside [0, 1]", lambda c: ((c < 0) | (c > 1)).sum()) for name in (*SHARES, *SCORES)),
    *(
        (
            (f"{name}_low", f"{name}_high"),
            f"above {name}_high",
            lambda c, high=f"{name}_high": (c > pl.col(high)).sum(),
        )
        for name in SCORES
    ),
)


class ContractError(ValueError):
    """Results break their data contracts: they must not be pushed."""


def _rules(columns: list[str]) -> dict[str, pl.Expr]:
    """The rules that apply to a table of ``columns``: ``"<column>: {} <what breaks it>"`` to its count."""
    rules = {
        f"{needs[0]}: {{}} {what}": count(pl.col(needs[0]))
        for needs, what, count in RULES
        if set(needs) <= set(columns)
    }
    return rules | _key([name for name in KEY if name in columns])


def _key(key: list[str]) -> dict[str, pl.Expr]:
    """The rule that the rows of a table with ``key`` columns are one per key, when ``id`` is one of them."""
    return {f"{', '.join(key)}: {{}} repeated": pl.len() - pl.struct(key).n_unique()} if "id" in key else {}


def problems(file: Path) -> list[str]:
    """What is wrong with the Parquet ``file``; empty when it keeps its contract."""
    rules = _rules(list(pl.read_parquet_schema(file)))
    if not rules:
        return []
    counts = pl.scan_parquet(file).select(pl.concat_list(*rules.values()).alias("broken")).collect()
    # pragma: no mutate start (one count per rule: strict or not, the pairs are the same)
    return [rule.format(n) for rule, n in zip(rules, counts["broken"][0], strict=True) if n]
    # pragma: no mutate end


def _parquet(folders: Iterable[Path]) -> list[Path]:
    """The Parquet files under ``folders``, sorted."""
    return sorted(file for folder in folders for file in folder.rglob("*.parquet"))


def enforce(folders: Iterable[Path]) -> None:
    """Raise ``ContractError`` with every problem of the Parquet files under ``folders``, if any."""
    if found := [f"{file}: {problem}" for file in _parquet(folders) for problem in problems(file)]:
        raise ContractError(
            "the results break their data contracts, nothing was pushed:\n" + "\n".join(found)
        )
