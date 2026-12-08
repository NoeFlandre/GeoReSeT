"""Data contracts: what every Parquet file must hold before a commit sends it to the Hub.

Each file is checked by the columns it has, so the same contract covers the photo shards, the index, the
scores, the captions and their embeddings: one row per photo (``platform`` and ``photo_id``, or ``photo_id``
alone in a table of one platform), both always present, a license for every photo, coordinates on the globe
for every stored photo, and landscape scores between 0 and 1. A column without a rule is free.

``hub.commit`` runs ``enforce`` on the files it adds, so a job that wrote a broken table fails loudly
instead of publishing it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

NOT_NULL = ("platform", "photo_id", "license")
ON_THE_GLOBE = {"lat": 90, "lon": 180}  # the bound of each coordinate, either side of zero
SHARES = ("score_landscape",)
# The index keeps every attempt with the coordinates its source gave: only stored photos must be on the globe.
STORED = pl.col("status") == "ok"


def _on_the_globe(bound: int, columns: list[str]) -> Callable[[pl.Expr], pl.Expr]:
    stored = STORED if "status" in columns else pl.lit(value=True)
    return lambda c: (stored & ~(c.abs() <= bound).fill_null(value=False)).sum()


def _checks(columns: list[str]) -> list[tuple[str, str, Callable[[pl.Expr], pl.Expr]]]:
    """Every column rule as (column, what breaks it, the count of rows that do)."""
    return [
        *((name, "null", pl.Expr.null_count) for name in NOT_NULL),
        *((name, f"outside [-{b}, {b}]", _on_the_globe(b, columns)) for name, b in ON_THE_GLOBE.items()),
        *((name, "outside [0, 1]", lambda c: (~c.is_between(0, 1)).sum()) for name in SHARES),
    ]


def _rules(columns: list[str]) -> dict[str, pl.Expr]:
    """The rules that apply to a table of ``columns``: ``"<column>: {} <what breaks it>"`` to its count."""
    checks = _checks(columns)
    found = {f"{name}: {{}} {what}": count(pl.col(name)) for name, what, count in checks if name in columns}
    return found | _key([name for name in ("platform", "photo_id") if name in columns])


def _key(key: list[str]) -> dict[str, pl.Expr]:
    """One row per photo, when the table names its photos."""
    return (
        {f"{', '.join(key)}: {{}} repeated": pl.len() - pl.struct(key).n_unique()}
        if "photo_id" in key
        else {}
    )


def problems(file: Path) -> list[str]:
    """What is wrong with the Parquet ``file``; empty when it keeps its contract."""
    rules = _rules(list(pl.read_parquet_schema(file)))
    if not rules:
        return []
    counts = pl.scan_parquet(file).select(pl.concat_list(*rules.values()).alias("broken")).collect()
    # pragma: no mutate start (one count per rule: strict or not, the pairs are the same)
    return [rule.format(n) for rule, n in zip(rules, counts["broken"][0], strict=True) if n]
    # pragma: no mutate end


class ContractError(ValueError):
    """A table breaks its data contract: it must not be sent."""


def enforce(files: Iterable[Path]) -> None:
    """Raise ``ContractError`` with every problem of the Parquet ``files`` (others are skipped), if any."""
    found = [
        f"{file}: {problem}" for file in files if file.suffix == ".parquet" for problem in problems(file)
    ]
    if found:
        raise ContractError("tables break their data contract, nothing was sent:\n" + "\n".join(found))
