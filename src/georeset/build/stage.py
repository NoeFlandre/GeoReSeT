"""Download each (source, region) from the corpus's ``sources/``, convert it to staged tables, delete it."""

import json
import shutil
import tempfile
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from georeset import hub
from georeset.build.release import REPO
from georeset.sources.base import Source, Staged

TABLES = ("polygons", "links", "sentences")


@dataclass(frozen=True)
class Task:
    """One region of one source to stage, at a fixed revision of the corpus."""

    source: Source
    stem: str
    rev: hub.Revision
    available: frozenset[str]


def stage_dir(work: Path, source: str, stem: str) -> Path:
    """The folder holding the staged tables of one region of one source."""
    return work / "stage" / source / stem


def write_staged(staged: Staged, out: Path) -> None:
    """Write the three tables atomically: a crash never leaves a half-staged region."""
    tmp = out.with_name(out.name + ".tmp")  # pragma: no mutate (private scratch name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for table in TABLES:
        getattr(staged, table).write_parquet(
            tmp / f"{table}.parquet", compression="zstd"
        )  # pragma: no mutate (speed/size only)
    tmp.rename(out)


def _wanted(task: Task) -> dict[str, str]:
    """The corpus paths of the region's files, by role, that the corpus holds."""
    paths = {role: task.source.path(p) for role, p in task.source.files(task.stem).items()}
    return {role: p for role, p in paths.items() if p in task.available}


def run_task(task: Task, work: Path, transforms: threading.Semaphore) -> Path:
    """Download freely, but convert under ``transforms`` to bound memory."""
    out = stage_dir(work, task.source.name, task.stem)
    if out.exists():
        return out
    wanted = _wanted(task)
    (work / "tmp").mkdir(parents=True, exist_ok=True)  # pragma: no mutate (idempotent setup)
    with tempfile.TemporaryDirectory(dir=work / "tmp") as tmp:
        local = {k: hub.download(REPO, p, task.rev, Path(tmp)) for k, p in wanted.items()}
        with transforms:
            write_staged(task.source.transform(local), out)
    return out


def tasks(sources: Iterable[Source], stems: Iterable[str]) -> list[Task]:
    """One task per source and region, all pinned to the corpus's current revision."""
    rev = hub.revision(REPO)
    available = hub.list_files(REPO, rev)
    regions = list(stems)
    return [Task(source, stem, rev, available) for source in sources for stem in regions]


def record_revisions(todo: list[Task], work: Path) -> None:
    """Pin the corpus commit the sources were read at, for the dataset card."""
    revisions = {REPO: todo[0].rev} if todo else {}
    work.mkdir(parents=True, exist_ok=True)  # pragma: no mutate (idempotent setup)
    (work / "revisions.json").write_text(json.dumps(revisions, indent=2))


def stage(todo: list[Task], work: Path, downloads: int, transforms: int) -> list[Path]:
    """Stage every task and return their folders; at most ``transforms`` transforms run at once."""
    record_revisions(todo, work)
    limit = threading.Semaphore(transforms)
    with ThreadPoolExecutor(downloads) as pool:  # pragma: no mutate (speed/size only)
        return list(pool.map(lambda t: run_task(t, work, limit), todo))
