"""Per-site work queue on NFS, shared by the workers of one Grid'5000 site.

One item is a fixed block of positions of the sentence order. Its state is the
folder its file sits in, under the site root:

- ``queue/item-NNNNN``: waiting for a worker of the site.
- ``claimed/<job>/item-NNNNN``: taken by one worker job. A rename is
  atomic on NFS, so two workers never take the same item.
- ``outbox/item-NNNNN.parquet``: finished results, written under a temporary
  name and renamed into place.

This module uses the standard library only, so it also runs on a frontend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

QUEUE = "queue"
CLAIMED = "claimed"
OUTBOX = "outbox"
PREFIX = "item-"
RESULT_SUFFIX = ".parquet"


@dataclass(frozen=True)
class Snapshot:
    """Items of one site, by state."""

    queue: frozenset[int]
    claimed: dict[str, frozenset[int]]
    outbox: frozenset[int]


def item_name(index: int) -> str:
    """Return the file name of an item, for example ``item-00042``."""
    return f"{PREFIX}{index:05d}"


def item_index(name: str) -> int | None:
    """Return the index in an item or result file name, or None for other files."""
    stem = name.removesuffix(RESULT_SUFFIX)
    digits = stem.removeprefix(PREFIX)
    if stem == digits or not digits.isdigit():
        return None
    return int(digits)


def result_name(index: int) -> str:
    """Return the outbox file name of an item."""
    return item_name(index) + RESULT_SUFFIX


def _indices(folder: Path) -> frozenset[int]:
    if not folder.is_dir():
        return frozenset()
    found = (item_index(entry.name) for entry in folder.iterdir())
    return frozenset(index for index in found if index is not None)


def snapshot(root: Path) -> Snapshot:
    """Return the items of a site root in each state."""
    claimed_dir = root / CLAIMED
    jobs = sorted(claimed_dir.iterdir()) if claimed_dir.is_dir() else []
    return Snapshot(
        queue=_indices(root / QUEUE),
        claimed={job.name: _indices(job) for job in jobs},
        outbox=_indices(root / OUTBOX),
    )


def enqueue(root: Path, indices: list[int]) -> None:
    """Add items to the site queue."""
    queue = root / QUEUE
    queue.mkdir(parents=True, exist_ok=True)
    for index in indices:
        (queue / item_name(index)).touch()


def dequeue(root: Path, indices: list[int]) -> list[int]:
    """Remove waiting items from the queue and return those actually removed."""
    removed = []
    for index in indices:
        try:
            (root / QUEUE / item_name(index)).unlink()
        except FileNotFoundError:
            continue
        removed.append(index)
    return removed


def claim(root: Path, job: str, count: int) -> list[int]:
    """Move up to ``count`` queued items, lowest first, into this job's claims."""
    target = root / CLAIMED / job
    target.mkdir(parents=True, exist_ok=True)
    taken: list[int] = []
    for index in sorted(_indices(root / QUEUE)):
        if len(taken) == count:
            break
        name = item_name(index)
        try:
            (root / QUEUE / name).rename(target / name)
        except FileNotFoundError:
            continue
        taken.append(index)
    return taken


def deliver(root: Path, job: str, index: int, written: Path) -> Path:
    """Move a finished result file into the outbox and drop the claim."""
    outbox = root / OUTBOX
    outbox.mkdir(parents=True, exist_ok=True)
    final = outbox / result_name(index)
    written.replace(final)
    (root / CLAIMED / job / item_name(index)).unlink(missing_ok=True)
    return final


def release(root: Path, job: str) -> list[int]:
    """Give a job's unfinished claims back to the queue and remove its folder."""
    folder = root / CLAIMED / job
    if not folder.is_dir():
        return []
    returned = sorted(_indices(folder))
    (root / QUEUE).mkdir(parents=True, exist_ok=True)
    for index in returned:
        name = item_name(index)
        (folder / name).replace(root / QUEUE / name)
    for leftover in folder.iterdir():
        leftover.unlink()
    folder.rmdir()
    return returned
