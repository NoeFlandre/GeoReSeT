"""One-off move of v5.0's vectors and labels to the naming the GeoReSeT datasets share (GeoReSeT#273).

Up to v4.0.2 the label rounds sit in ``labels/<round>/`` (``labels/lfm25-dspark-p2fb4856/``), and no
vector or label file says in its footer which model made it. v5.0 (#276):

* moves each round to its model's alias, ``labels/lfm25/`` and ``labels/gemma4/`` (``attach.folder``);
  the round names stay the keys of ``labels/rounds.json``;
* writes the provenance footer (``georeset_common.layout.provenance``: ``model``, ``model_revision``,
  ``code_commit``) on every file of ``embeddings/``, ``embeddings_en/`` and the rounds, plus ``round`` on
  the labels. ``code_commit`` is this job's: the commit that wrote the file.

Each file is downloaded, rewritten with its rows untouched, checked equal to what was read, and committed to
the pull request in batches, so the work folder holds one batch at a time. Remove this module once v5.0 is
tagged.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
from georeset_common.layout import code_commit, provenance
from georeset_common.log import say
from huggingface_hub import HfApi, RepoFile

from georeset import hub
from georeset.label import attach
from georeset.publish import themes

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from huggingface_hub import CommitOperation

REPO = "NoeFlandre/GeoReSeT-Corpus"
VECTORS = ("embeddings", "embeddings_en")
ROUNDS = "labels/rounds.json"
BATCH_BYTES = 20 * 10**9  # per commit: the work folder holds one batch, read and rewritten


@dataclass(frozen=True)
class Move:
    """One file of the release: where it is, where it goes, and the footer it gets (none: moved as is)."""

    old: str
    new: str
    footer: dict[bytes, bytes] | None
    size: int


def new_path(path: str) -> str:
    """Where a file of the release sits from v5.0 on: a round's files go to its alias's folder."""
    for round_name in attach.ALIASES:
        prefix = f"labels/{round_name}/"
        if path.startswith(prefix):
            return f"{attach.folder(round_name)}/{path.removeprefix(prefix)}"
    return path


def round_models(rounds: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """Each round's model and its revision, from ``rounds.json`` (``config.model`` is ``<id>@<commit>``)."""
    models: dict[str, tuple[str, str]] = {}
    for name, entry in rounds.items():
        pinned = str(entry["config"]["model"])
        model, revision = pinned.split("@", 1)
        models[name] = (model, revision)
    return models


def footer(path: str, models: Mapping[str, tuple[str, str]], commit: str) -> dict[bytes, bytes] | None:
    """The provenance footer of the Parquet file ``path``: none for a file that is only moved."""
    if not path.endswith(".parquet"):
        return None
    if path.split("/", 1)[0] in VECTORS:
        return provenance(model=themes.MODEL, model_revision=themes.MODEL_REVISION, code_commit=commit)
    for round_name, (model, revision) in models.items():
        if path.startswith(f"labels/{round_name}/"):
            return provenance(model=model, model_revision=revision, code_commit=commit, round=round_name)
    return None


def plan(sizes: Mapping[str, int], models: Mapping[str, tuple[str, str]], commit: str) -> list[Move]:
    """The files that change, rewritten or moved, in path order; every other file stays as it is."""
    moves = (
        Move(path, new_path(path), footer(path, models, commit), size) for path, size in sorted(sizes.items())
    )
    return [move for move in moves if move.footer is not None or move.new != move.old]


def _bytes(move: Move) -> int:
    """What ``move`` puts in the work folder: the file to rewrite, nothing for a file only moved."""
    return move.size if move.footer else 0


def batches(moves: Iterable[Move], limit: int = BATCH_BYTES) -> list[list[Move]]:
    """``moves`` in commits of at most ``limit`` bytes of files to rewrite (a larger file goes alone)."""
    done: list[list[Move]] = [[]]
    total = 0
    for move in moves:
        if done[-1] and total + _bytes(move) > limit:
            done.append([])
            total = 0
        done[-1].append(move)
        total += _bytes(move)
    return list(filter(None, done))


def rewrite(source: Path, target: Path, stamp: Mapping[bytes, bytes]) -> int:
    """Write ``source`` to ``target`` with ``stamp`` added to its footer; check the rows; return them.

    Raises ``ValueError`` if the file read back differs from the source in any row or column.
    """
    table = pq.read_table(source)
    stamped = table.replace_schema_metadata({**(table.schema.metadata or {}), **stamp})
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(stamped, target, compression="zstd")
    back = pq.read_table(target)
    if not back.equals(table) or not stamp.items() <= (back.schema.metadata or {}).items():
        msg = f"{source}: the rewritten file differs from the release"
        raise ValueError(msg)
    return int(table.num_rows)


def operations(batch: list[Move], written: Mapping[str, Path]) -> list[CommitOperation]:
    """One commit: the rewritten files at their new path, moved ones copied, and old paths deleted."""
    copies = {m.new: m.old for m in batch if m.footer is None}
    deletes = [m.old for m in batch if m.new != m.old]
    return hub.operations(written, deletes, copies)


def _commit(
    pr: int, rev: str, batch: list[Move], work: Path, number: int
) -> dict[str, int]:  # pragma: no cover
    """Rewrite the batch's files under ``work``, commit the batch to ``pr``; return what it changed."""
    written: dict[str, Path] = {}
    rows = 0
    for move in batch:
        if move.footer:
            source = hub.download(REPO, move.old, rev, work / "in")
            rows += rewrite(source, work / "out" / move.new, move.footer)
            written[move.new] = work / "out" / move.new
            source.unlink()
    message = f"v5.0: vectors and labels with their provenance ({number})"
    hub.commit_to_pr(REPO, pr, operations(batch, written), message)
    shutil.rmtree(work, ignore_errors=True)
    return {"files": len(written), "moved": len(batch) - len(written), "rows": rows}


def _sizes(rev: str) -> dict[str, int]:  # pragma: no cover (Hub listing)
    """Every file of the revision ``rev`` and its size."""
    tree = HfApi().list_repo_tree(REPO, revision=rev, repo_type="dataset", recursive=True)
    return {entry.path: entry.size for entry in tree if isinstance(entry, RepoFile)}


def run(pr: int, work: Path) -> dict[str, int]:  # pragma: no cover (Grid'5000 CPU job)
    """Move pull request ``pr`` to v5.0's names and footers; return the files and rows rewritten."""
    rev = hub.pull_request_revision(REPO, pr)
    models = round_models(json.loads(hub.download(REPO, ROUNDS, rev).read_text()))
    report: dict[str, int] = {"files": 0, "moved": 0, "rows": 0}
    for number, batch in enumerate(batches(plan(_sizes(rev), models, code_commit())), 1):
        changed = _commit(pr, rev, batch, work, number)
        for key, value in changed.items():
            report[key] += value
        say({"batch": number, **report})
    return report
