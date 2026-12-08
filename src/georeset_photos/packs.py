"""Packed files: the rows of consecutive shards in one Parquet file, named after the range it covers.

The steps write one file per photo shard (`shard-NNNNN.parquet`), and the iNaturalist embeddings and scores
one file per part of their own table (`part-NNNNN.parquet`). The dataset holds small files folded into
packs, `shards-AAAAA-BBBBB.parquet` (or `parts-AAAAA-BBBBB.parquet`): files of at most 40 MB that hold the
rows of files AAAAA to BBBBB, each row with its file in a `shard` (or `part`) column, written as in the index:
`<source>/shard-NNNNN.parquet`. A step treats a shard as done when any file covers it, and only works on
single files, so it never reads a pack.

Files that always go together are a family: the captions of a model and their embeddings, the photo embeddings
and their scores. A family is packed with the same ranges in every folder, so its files keep matching names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

_NAME = re.compile(r"^(shard|part)(s?)-(\d{5})(?:-(\d{5}))?\.parquet$")


@dataclass(frozen=True)
class Covered:
    """What one file name covers: its unit (shard or part), and the first and last numbers."""

    unit: str
    first: int
    last: int
    packed: bool

    def names(self) -> list[str]:
        """The single file names this file covers."""
        return [single_name(self.unit, n) for n in range(self.first, self.last + 1)]


def parse(name: str) -> Covered | None:
    """What the file `name` covers, or None for a name that is neither a single file nor a pack."""
    match = _NAME.match(name)
    if match is None:
        return None
    unit, plural, first, last = match.groups()
    if bool(plural) != (last is not None):
        return None
    start = int(first)
    return Covered(unit, start, int(last) if last else start, packed=bool(plural))


def single_name(unit: str, number: int) -> str:
    """The name of a single file, e.g. ('shard', 7) -> shard-00007.parquet."""
    return f"{unit}-{number:05d}.parquet"


def is_single(path: str) -> bool:
    """Whether the file at `path` holds one shard (or part), not a pack."""
    covered = parse(Path(path).name)
    return covered is not None and not covered.packed


def done_names(paths: Iterable[str]) -> set[str]:
    """The single file names covered by `paths`: a single file covers itself, a pack its range."""
    names: set[str] = set()
    for path in paths:
        covered = parse(Path(path).name)
        if covered is not None:
            names.update(covered.names())
    return names


def expand(paths: Iterable[str]) -> set[str]:
    """`paths` with every pack replaced by the single files it covers, in the same folder."""
    out: set[str] = set()
    for path in paths:
        folder, _, name = path.rpartition("/")
        covered = parse(name)
        names = covered.names() if covered is not None else [name]
        out.update(f"{folder}/{n}" if folder else n for n in names)
    return out
