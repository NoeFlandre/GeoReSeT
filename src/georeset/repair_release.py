"""The release of the label repair: every sentence in ``data/``, each round with one decision per row.

The staged results of the repair (``label.repair``) are merged into the release:

* LFM2.5's failed rows leave ``unlabelled/`` for ``data/``, sorted into their region like the rest;
  ``unlabelled/`` keeps the texts the splitter left whole, without ``status`` and ``failure_reason``.
* Each round's ``decisions.parquet`` gets a row for every sentence of ``data/`` and an ``answer`` column:
  ``reasoned``, ``direct`` or ``forced`` (null when ``failed``).
* Each round's ``raw/`` gets the outputs the repair generated, in one more file.

A text is answered once, so its decision goes to every row that holds it (joined on ``text_sha256``).
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from georeset import contracts, hub
from georeset.build.release import REPO
from georeset.build.write import write_stream
from georeset.label.parse import Answer, Decision
from georeset.label.repair import DECIDED, KINDS, ROUNDS, STAGING, staged
from georeset.label.text import sha256_text

DECISIONS = ["id", "text_sha256", "decision", "failure", "answer"]
UNLABELLED_ONLY = ["status", "failure_reason"]


def keyed(rows: pl.LazyFrame) -> pl.LazyFrame:
    """``rows`` with the hash of their text, the key of every label."""
    return rows.with_columns(text_sha256=pl.col("text").map_elements(sha256_text, return_dtype=pl.String))


def decisions(old: pl.LazyFrame, moved: pl.LazyFrame, verdicts: pl.LazyFrame) -> pl.LazyFrame:
    """A round's decisions: its old rows, replaced where the repair has a verdict, then the moved rows.

    ``old``: the round's published decisions; ``moved``: ``id`` and ``text_sha256`` of the rows that join
    ``data/``; ``verdicts``: ``best`` of the round's repair results. A row no verdict reaches keeps what it
    had: an old decision was ``reasoned``; a moved row stays ``failed`` with its LFM2.5 failure. A moved
    row the round already had is held once.
    """
    reasoned = pl.when(DECIDED).then(pl.lit(str(Answer.REASONED)))
    kept = old.join(moved, on="id", how="anti").with_columns(answer=reasoned).select(DECISIONS)
    joined = pl.concat(
        [
            kept,
            moved.select(
                "id",
                "text_sha256",
                decision=pl.lit(str(Decision.FAILED)),
                failure="failure_reason",
                answer=pl.lit(None, pl.String),
            ),
        ]
    )
    updated = joined.join(verdicts, on="text_sha256", how="left", suffix="_new", maintain_order="left")
    has_new = pl.col("decision_new").is_not_null()
    return updated.select(
        "id",
        "text_sha256",
        *(
            pl.when(has_new).then(f"{name}_new").otherwise(name).alias(name)
            for name in ("decision", "failure", "answer")
        ),
    )


def moved_rows(unlabelled: pl.LazyFrame) -> pl.LazyFrame:
    """The rows LFM2.5 failed on, in the columns of ``data/``: they join ``data/``."""
    return unlabelled.filter(pl.col("status") == str(Decision.FAILED)).drop(UNLABELLED_ONLY)


def still_unsplit(unlabelled: pl.LazyFrame) -> pl.LazyFrame:
    """What ``unlabelled/`` keeps: the texts the splitter left whole, in the columns of ``data/``."""
    return unlabelled.filter(pl.col("status") == "unsplit").drop(UNLABELLED_ONLY)


def merged(folder: pl.LazyFrame, moved: pl.LazyFrame) -> pl.LazyFrame:
    """A ``data/<source>/<language>/`` folder with its moved rows, each at the end of its region."""
    return pl.concat([folder, moved]).sort("region", maintain_order=True)


# --- The job: the release and the staged results in, a pull request of the release out ---------------------

SOURCE_GROUP = {
    "website": "website",
    "osm_description": "description",
    "wikipedia": "wiki",
    "wikivoyage": "wiki",
}
PR_TITLE = "v4.0: every sentence in data/, labelled by both models (label repair)"
RAW_COLUMNS = {
    "lfm25": ["group", "text_sha256", "raw_output", "finish_reason", "truncated"],
    "gemma4": ["text_sha256", "raw_output", "finish_reason", "truncated", "generated_tokens"],
}


def raw_rows(results: pl.LazyFrame, columns: Sequence[str], groups: pl.LazyFrame) -> pl.LazyFrame:
    """The repair's outputs in the columns of a round's ``raw/`` files, one per text.

    ``groups``: ``text_sha256`` and the upstream ``group`` of a text, for LFM2.5's files, which have one.
    """
    rows = results.unique("text_sha256", keep="last").with_columns(truncated=pl.lit(value=False))
    if "group" in columns:
        rows = rows.join(groups.unique("text_sha256", keep="first"), on="text_sha256", how="left")
    return rows.select(columns)


def renamed(names: Sequence[str], added: int) -> dict[str, str]:
    """``train-XXXXX-of-YYYYY`` names renumbered for ``added`` more files: old name -> new name."""
    total = len(names) + added
    return {
        name: name.rsplit("/", 1)[0] + f"/train-{i:05d}-of-{total:05d}.parquet"
        for i, name in enumerate(names)
    }


def assemble(staging: int, scratch: Path) -> str:  # pragma: no cover
    """The release on ``main`` with the results staged in pull request ``staging``, as a new pull request.

    Returns the new pull request's URL. Nothing is pushed unless the rows keep their data contracts.
    """
    rev = hub.revision(REPO)
    published, src, out = hub.list_files(REPO, rev), scratch / "in", scratch / "out"
    patterns = ["data/*", "unlabelled/*", "labels/*/decisions.parquet", "labels/rounds.json"]
    hub.snapshot(REPO, rev, src, patterns)
    hub.snapshot(REPO, hub.Revision(f"refs/pr/{staging}"), scratch, [f"{STAGING}/*"])
    unlabelled = pl.scan_parquet(src / "unlabelled" / "*.parquet")
    failed = unlabelled.filter(pl.col("status") == str(Decision.FAILED))
    moved_ids = keyed(failed.select("id", "text", "failure_reason", "source")).collect()
    adds: dict[str, Path] = {}
    copies: dict[str, str] = {}
    for key in ROUNDS:
        round_adds, round_copies = _round(key, moved_ids, published, scratch)
        adds |= round_adds
        copies |= round_copies
    folders = _write_rows(unlabelled, published, src, out)
    adds["labels/rounds.json"] = _rounds_json(src, out, staging)
    for folder, written in folders.items():
        adds |= {f"{folder}/{path.name}": path for path in written}
    pr = hub.open_pull_request(REPO, PR_TITLE)
    operations = hub.operations(adds, copies, deletes(published, list(folders), adds, copies))
    hub.commit_to_pr(REPO, pr, operations, PR_TITLE)
    return f"https://huggingface.co/datasets/{REPO}/discussions/{pr}"


def _round(
    key: str, moved_ids: pl.DataFrame, published: frozenset[str], scratch: Path
) -> tuple[dict[str, Path], dict[str, str]]:  # pragma: no cover
    """One round's new files (its decisions, one more ``raw/`` file) and the renames of its ``raw/`` files."""
    folder, out = f"labels/{ROUNDS[key].name}", scratch / "out" / key
    out.mkdir(parents=True, exist_ok=True)
    old = pl.scan_parquet(scratch / "in" / folder / "decisions.parquet")
    decisions(old, moved_ids.lazy(), staged(scratch, KINDS[key])).sink_parquet(out / "decisions.parquet")
    names = sorted(f for f in published if f.startswith(f"{folder}/raw/") and f.endswith(".parquet"))
    groups = moved_ids.lazy().select("text_sha256", group=pl.col("source").replace_strict(SOURCE_GROUP))
    raw_rows(_results(scratch, KINDS[key]), RAW_COLUMNS[key], groups).sink_parquet(out / "raw.parquet")
    last = f"{folder}/raw/train-{len(names):05d}-of-{len(names) + 1:05d}.parquet"
    return {f"{folder}/decisions.parquet": out / "decisions.parquet", last: out / "raw.parquet"}, renamed(
        names, 1
    )


def _write_rows(
    unlabelled: pl.LazyFrame, published: frozenset[str], src: Path, out: Path
) -> dict[str, list[Path]]:  # pragma: no cover
    """The rewritten ``data/`` folders and ``unlabelled/``, checked against their contracts."""
    moved = keyed(moved_rows(unlabelled)).collect().drop("text_sha256")
    whole = still_unsplit(unlabelled).collect()
    folders = _write_data(moved, published, src, out) | {
        "unlabelled": _write_table(whole, out / "unlabelled", _count(published, "unlabelled"))
    }
    contracts.enforce(out / "data")
    contracts.enforce(out / "unlabelled")
    return folders


def _rounds_json(src: Path, out: Path, staging: int) -> Path:  # pragma: no cover
    """``labels/rounds.json`` with each round's repair settings."""
    rounds = json.loads((src / "labels" / "rounds.json").read_text())
    for rnd in ROUNDS.values():
        rounds[rnd.name]["repair"] = {
            "staging_pull_request": staging,
            "forced_sampling": rnd.forced,
            "sampling": rnd.sampling,
        }
    path = out / "labels" / "rounds.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rounds, indent=2, sort_keys=True) + "\n")
    return path


def deletes(
    published: frozenset[str], folders: Sequence[str], adds: Mapping[str, Path], copies: Mapping[str, str]
) -> list[str]:
    """The release's files to delete: those of a rewritten folder not written again, and renamed ones."""
    stale = {f for f in published if f.rpartition("/")[0] in folders} - adds.keys()
    return sorted(stale | {old for old, new in copies.items() if old != new})


def _results(scratch: Path, kinds: Sequence[str]) -> pl.LazyFrame:
    """The staged results that hold outputs (not the re-read ones), kind by kind."""
    paths = [
        p
        for kind in kinds
        if kind != "gemma4-reread"
        for p in sorted((scratch / STAGING / kind).glob("*.parquet"))
    ]
    return pl.concat([pl.scan_parquet(path) for path in paths])


def _count(published: frozenset[str], folder: str) -> int:
    """How many Parquet files ``folder`` of the release has (at least one)."""
    return max(1, sum(1 for f in published if f.rpartition("/")[0] == folder and f.endswith(".parquet")))


def _write_table(frame: pl.DataFrame, folder: Path, shards: int) -> list[Path]:
    """``frame`` written to ``folder`` in ``shards`` files."""
    return write_stream([frame], frame.height, folder, max(1, math.ceil(frame.height / shards)))


def _write_data(
    moved: pl.DataFrame, published: frozenset[str], src: Path, out: Path
) -> dict[str, list[Path]]:
    """Each ``data/<source>/<language>/`` folder that gets moved rows, rewritten with them, as many files."""
    written = {}
    for (source, language), rows in moved.group_by("source", "language"):
        folder = f"data/{source}/{language}"
        local = sorted((src / folder).glob("*.parquet"))
        old = pl.scan_parquet(local) if local else rows.clear().lazy()
        frame = merged(old, rows.lazy()).collect()
        written[folder] = _write_table(frame, out / folder, _count(published, folder))
    return written
