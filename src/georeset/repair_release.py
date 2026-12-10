"""The release of the label repair: every sentence in ``data/``, each round with one decision per row.

The staged results of the repair (``label.repair``) are merged into the release:

* LFM2.5's failed rows leave ``unlabelled/`` for ``data/``, sorted into their region like the rest, and so
  do the rows made of the texts the splitter left whole (``georeset.leftovers``): ``unlabelled/`` is deleted.
* Wikipedia and Wikivoyage rows lose the edit link they started with, and wait for a new translation.
* Each round's ``decisions.parquet`` gets a row for every sentence of ``data/`` and an ``answer`` column:
  ``reasoned`` or ``direct`` (null when ``failed``).
* Each round's ``raw/`` holds one output per text in the same columns (``RAW``): the published ones, LFM2.5's
  with their ``generated_tokens`` from the upstream generations, and in one more file the repair's and
  LFM2.5's last output for each text it failed on (``failed_outputs``), which v3.0 left out.
* Each round's ``agreement.json`` says how its decisions agree with its raw outputs parsed again;
  ``labels/agreement.json`` how the two rounds agree; ``labels/rounds.json`` gets each round's GPU-hours.

A text is answered once, so its decision goes to every row that holds it (joined on ``text_sha256``).
"""

import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from georeset import contracts, hub, leftovers
from georeset.build.release import REPO
from georeset.build.write import write_stream
from georeset.label.parse import Answer, Decision, Failure
from georeset.label.repair import (
    DECIDED,
    GENERATIONS,
    KINDS,
    LEFTOVERS,
    RESULT,
    ROUNDS,
    STAGING,
    parquet_files,
    reread,
    staged,
)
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


def joining(failed: pl.LazyFrame, new: pl.LazyFrame, edits: pl.LazyFrame) -> pl.LazyFrame:
    """``id``, ``text``, ``failure_reason`` and ``source`` of every row a round needs a decision for anew.

    LFM2.5's failed rows, the new rows and the edited rows kept: a round's old decision of an edited row was
    for its old text.
    """
    none = pl.lit(None, pl.String).alias("failure_reason")
    return pl.concat(
        [
            failed.select("id", "text", "failure_reason", "source"),
            new.select("id", "text", none, "source"),
            edits.filter("kept").select("id", "text", none, "source"),
        ]
    )


def merged(folder: pl.LazyFrame, moved: pl.LazyFrame) -> pl.LazyFrame:
    """A ``data/<source>/<language>/`` folder with its moved rows, each at the end of its region."""
    return pl.concat([folder, moved]).sort("region", maintain_order=True)


# --- Each round's raw outputs, in one layout, and how well the parser reads them ----------------------------

RAW = ["text_sha256", "raw_output", "finish_reason", "truncated", "generated_tokens"]
OUTPUT_KEY = pl.col("raw_output").hash()  # one output among a text's generations (within one job)


def raw_rows(results: pl.LazyFrame) -> pl.LazyFrame:
    """The repair's outputs as ``raw/`` rows, one per text (its last); ``truncated`` when cut off."""
    rows = results.unique("text_sha256", keep="last", maintain_order=True)
    return rows.with_columns(truncated=pl.col("failure").eq_missing(str(Failure.TRUNCATED))).select(RAW)


def failed_outputs(generations: pl.LazyFrame, failed: pl.Series) -> pl.LazyFrame:
    """LFM2.5's last output for each of the ``failed`` texts, whatever the failure, as ``raw/`` rows.

    The published ``raw/`` holds only outputs that ran to their end and parsed; these keep the failures'
    evidence once the upstream generations are gone.
    """
    outputs = generations.filter(pl.col("text_sha256").is_in(failed.implode()))
    return outputs.sort("created_at").unique("text_sha256", keep="last", maintain_order=True).select(RAW)


def new_raw(repaired: pl.DataFrame, earlier: pl.DataFrame | None) -> pl.DataFrame:
    """A round's new ``raw/`` rows: the repair's outputs and the ``earlier`` ones; the repair's win a tie."""
    rows = repaired if earlier is None else pl.concat([earlier, repaired])
    return rows.unique("text_sha256", keep="last", maintain_order=True)


def output_tokens(generations: pl.LazyFrame) -> pl.LazyFrame:
    """``text_sha256``, the key of an output and its ``generated_tokens``, from the upstream generations."""
    keyed_outputs = generations.select("text_sha256", "generated_tokens", output=OUTPUT_KEY)
    return keyed_outputs.unique(["text_sha256", "output"], keep="first")


def rewritten(old: pl.LazyFrame, replaced: pl.LazyFrame, tokens: pl.LazyFrame | None = None) -> pl.LazyFrame:
    """A published ``raw/`` file in the ``RAW`` columns, without the texts the repair answers again.

    ``tokens`` (``output_tokens``) gives LFM2.5's files the ``generated_tokens`` they lack.
    """
    rows = old.join(replaced.select("text_sha256"), on="text_sha256", how="anti", maintain_order="left")
    if tokens is not None:
        rows = rows.with_columns(output=OUTPUT_KEY).join(
            tokens, on=["text_sha256", "output"], how="left", maintain_order="left"
        )
    return rows.select(RAW)


def job_spans(generations: pl.LazyFrame) -> pl.LazyFrame:
    """Each job's (``site``, ``oar_job_id``) first and last output in ``generations``."""
    when = pl.col("created_at").str.to_datetime(time_zone="UTC")
    return generations.group_by("site", "oar_job_id").agg(first=when.min(), last=when.max())


def gpu_hours(spans: pl.LazyFrame) -> float:
    """GPU-hours of the jobs in ``spans`` (``job_spans``, from one or more files): first to last output."""
    jobs = spans.group_by("site", "oar_job_id").agg(span=pl.col("last").max() - pl.col("first").min())
    seconds = jobs.select(pl.col("span").dt.total_seconds().sum()).collect().item()
    return round(seconds / 3600, 1)


def agreement(decisions: pl.LazyFrame, parsed: pl.LazyFrame) -> dict[str, int]:
    """How the round's ``decisions`` (one per row) agree with its raw outputs parsed again (one per text)."""
    rows = decisions.join(parsed.select("text_sha256", parsed="decision"), on="text_sha256", how="left")
    found = pl.col("parsed").is_not_null()
    counts = rows.select(
        rows=pl.len(),
        parsed=found.sum(),
        agree=(found & (pl.col("decision") == pl.col("parsed"))).sum(),
        disagree=(found & (pl.col("decision") != pl.col("parsed"))).sum(),
        missing=(~found).sum(),
    )
    return {name: int(value) for name, value in counts.collect().row(0, named=True).items()}


def models_agreement(lfm: pl.LazyFrame, gemma: pl.LazyFrame) -> dict[str, int]:
    """How the two rounds' decisions (joined on ``id``) agree where both decide."""
    both = lfm.select("id", lfm="decision").join(gemma.select("id", gemma="decision"), on="id")
    decided = pl.col("lfm").is_in(["yes", "no"]) & pl.col("gemma").is_in(["yes", "no"])
    counts = both.select(
        rows=pl.len(),
        both_decided=decided.sum(),
        agree=(decided & (pl.col("lfm") == pl.col("gemma"))).sum(),
        disagree=(decided & (pl.col("lfm") != pl.col("gemma"))).sum(),
        lfm_failed=(pl.col("lfm") == str(Decision.FAILED)).sum(),
        gemma_failed=(pl.col("gemma") == str(Decision.FAILED)).sum(),
    )
    return {name: int(value) for name, value in counts.collect().row(0, named=True).items()}


# --- The job: the release and the staged results in, a pull request of the release out ---------------------

PR_TITLE = "v4.0: every sentence in data/, labelled by both models (label repair)"


def assemble(staging: int, scratch: Path) -> str:  # pragma: no cover
    """The release on ``main`` with the results staged in pull request ``staging``, as a new pull request.

    Returns the new pull request's URL. Nothing is pushed unless the rows keep their data contracts.
    """
    rev, published, src, out = _inputs(staging, scratch)
    unlabelled = pl.scan_parquet(src / "unlabelled" / "*.parquet")
    failed = unlabelled.filter(pl.col("status") == str(Decision.FAILED))
    new = pl.scan_parquet(scratch / LEFTOVERS / "rows.parquet")
    edits = pl.scan_parquet(scratch / LEFTOVERS / "edits.parquet")
    moved_ids = keyed(joining(failed, new, edits)).collect()
    gone = edits.filter(~pl.col("kept")).select("id").collect()
    tokens, earlier, lfm_hours = _upstream(scratch, moved_ids["text_sha256"])
    adds = _round("lfm25", moved_ids, rev, published, scratch, gone=gone, tokens=tokens, earlier=earlier)
    adds |= _round("gemma4", moved_ids, rev, published, scratch, gone=gone)
    folders = _write_rows(pl.concat([moved_rows(unlabelled), new]), edits, published, src, out)
    adds |= _labels_json(src, out, staging, {"lfm25": lfm_hours, "gemma4": None})
    for folder, written in folders.items():
        adds |= {f"{folder}/{path.name}": path for path in written}
    rewrite = [*folders, "unlabelled", *(f"labels/{rnd.name}/raw" for rnd in ROUNDS.values())]
    pr = hub.open_pull_request(REPO, PR_TITLE)
    hub.commit_to_pr(REPO, pr, hub.operations(adds, deletes(published, rewrite, adds)), PR_TITLE)
    return f"https://huggingface.co/datasets/{REPO}/discussions/{pr}"


def _inputs(
    staging: int, scratch: Path
) -> tuple[hub.Revision, frozenset[str], Path, Path]:  # pragma: no cover
    """Main and the staged results, downloaded: the commit, its files, ``in/`` and ``out/``."""
    rev = hub.revision(REPO)
    published, src, out = hub.list_files(REPO, rev), scratch / "in", scratch / "out"
    patterns = ["data/*", "unlabelled/*", "labels/*/decisions.parquet", "labels/rounds.json"]
    hub.snapshot(REPO, rev, src, patterns)
    hub.snapshot(REPO, hub.Revision(f"refs/pr/{staging}"), scratch, [f"{STAGING}/*"])
    return rev, published, src, out


def release_data(staging: int, scratch: Path) -> Path:  # pragma: no cover
    """The ``data/`` of the pull request ``assemble`` opens, written as it writes it, without its rounds.

    Returns the folder that holds it (``data/<source>/<language>/``, nothing else): the translation can be
    planned from it while the rounds are still being assembled.
    """
    _, published, src, out = _inputs(staging, scratch)
    unlabelled = pl.scan_parquet(src / "unlabelled" / "*.parquet")
    rows = pl.concat([moved_rows(unlabelled), pl.scan_parquet(scratch / LEFTOVERS / "rows.parquet")])
    edits = pl.scan_parquet(scratch / LEFTOVERS / "edits.parquet")
    for folder in _write_rows(rows, edits, published, src, out):
        shutil.rmtree(src / folder, ignore_errors=True)
        (src / folder).parent.mkdir(parents=True, exist_ok=True)
        (out / folder).rename(src / folder)
    for other in ("unlabelled", "labels"):
        shutil.rmtree(src / other)
    return src


def _upstream(
    scratch: Path, failed: pl.Series
) -> tuple[pl.LazyFrame, pl.DataFrame, float]:  # pragma: no cover
    """LFM2.5's upstream generations, read file by file, and what v4.0 takes from them.

    Each output's tokens, the ``failed`` texts' last outputs (``failed_outputs``), and the round's GPU-hours.
    """
    tokens: list[pl.DataFrame] = []
    earlier: list[pl.DataFrame] = []
    spans: list[pl.DataFrame] = []
    for repo, rev in GENERATIONS.items():
        for name in parquet_files(repo, rev, "generations/"):
            hub.PACER.wait()
            path = hub.download(repo, name, rev, scratch / "generations")
            tokens.append(output_tokens(pl.scan_parquet(path)).collect())
            earlier.append(
                pl.scan_parquet(path).filter(pl.col("text_sha256").is_in(failed.implode())).collect()
            )
            spans.append(job_spans(pl.scan_parquet(path)).collect())
            path.unlink()
    unique: pl.DataFrame = pl.concat(tokens).unique(["text_sha256", "output"], keep="first")
    outputs = failed_outputs(pl.concat(earlier, how="diagonal_relaxed").lazy(), failed).collect()
    return unique.lazy(), outputs, gpu_hours(pl.concat(spans).lazy())


def _round(
    key: str,
    moved_ids: pl.DataFrame,
    rev: hub.Revision,
    published: frozenset[str],
    scratch: Path,
    *,
    gone: pl.DataFrame,
    tokens: pl.LazyFrame | None = None,
    earlier: pl.DataFrame | None = None,
) -> dict[str, Path]:  # pragma: no cover
    """One round's new files: its decisions, its ``raw/`` files rewritten plus the repair's, its agreement.

    The rows ``gone`` from ``data/`` lose their decision; ``earlier`` (LFM2.5's outputs for its failed texts)
    join the repair's, which win for a text both hold, in one new file (none when both are empty).
    """
    rnd = ROUNDS[key]
    folder, out = f"labels/{rnd.name}", scratch / "out" / f"labels/{rnd.name}"
    (out / "raw").mkdir(parents=True, exist_ok=True)
    old = pl.scan_parquet(scratch / "in" / folder / "decisions.parquet").join(
        gone.lazy(), on="id", how="anti"
    )
    decisions(old, moved_ids.lazy(), staged(scratch, KINDS[key])).sink_parquet(out / "decisions.parquet")
    new = new_raw(raw_rows(_results(scratch, KINDS[key])).collect(), earlier)
    names = sorted(f for f in published if f.startswith(f"{folder}/raw/") and f.endswith(".parquet"))
    total, parsed = len(names) + (new.height > 0), [reread(new, rnd.markers)]
    adds: dict[str, Path] = {}
    for i, name in enumerate(names):
        path = hub.download(REPO, name, rev, scratch / "raw")
        rows = rewritten(pl.scan_parquet(path), new.lazy(), tokens).collect()
        adds[f"{folder}/raw/train-{i:05d}-of-{total:05d}.parquet"] = _write(
            rows, out / "raw" / f"{i}.parquet"
        )
        parsed.append(reread(rows, rnd.markers))
        path.unlink()
    adds |= _new_file(new, f"{folder}/raw/train-{total - 1:05d}-of-{total:05d}.parquet", out / "raw")
    report = agreement(pl.scan_parquet(out / "decisions.parquet"), pl.concat(parsed).lazy())
    (out / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
    return {
        **adds,
        f"{folder}/decisions.parquet": out / "decisions.parquet",
        f"{folder}/agreement.json": out / "agreement.json",
    }


def _new_file(new: pl.DataFrame, name: str, out: Path) -> dict[str, Path]:  # pragma: no cover
    """The round's file of new ``raw/`` rows, named ``name``; none when there are none."""
    return {name: _write(new, out / "new.parquet")} if new.height else {}


def _write(frame: pl.DataFrame, path: Path) -> Path:  # pragma: no cover
    frame.write_parquet(path)
    return path


def _write_rows(
    moved: pl.LazyFrame, edits: pl.LazyFrame, published: frozenset[str], src: Path, out: Path
) -> dict[str, list[Path]]:  # pragma: no cover
    """The rewritten ``data/`` folders, checked against their contracts."""
    folders = _write_data(moved.collect(), edits, published, src, out)
    contracts.enforce(out / "data")
    return folders


def _labels_json(
    src: Path, out: Path, staging: int, hours: Mapping[str, float | None]
) -> dict[str, Path]:  # pragma: no cover
    """``labels/rounds.json`` with each round's repair settings and GPU-hours; ``labels/agreement.json``."""
    rounds = json.loads((src / "labels" / "rounds.json").read_text())
    for key, rnd in ROUNDS.items():
        rounds[rnd.name]["gpu_hours"] = hours[key]
        rounds[rnd.name]["repair"] = {
            "staging_pull_request": staging,
            "template": rnd.template,
            "sampling": rnd.sampling,
        }
    labels = out / "labels"
    (labels / "rounds.json").write_text(json.dumps(rounds, indent=2, sort_keys=True) + "\n")
    lfm, gemma = (pl.scan_parquet(labels / rnd.name / "decisions.parquet") for rnd in ROUNDS.values())
    (labels / "agreement.json").write_text(json.dumps(models_agreement(lfm, gemma), indent=2) + "\n")
    return {"labels/rounds.json": labels / "rounds.json", "labels/agreement.json": labels / "agreement.json"}


def deletes(published: frozenset[str], folders: Sequence[str], adds: Mapping[str, Path]) -> list[str]:
    """The release's files to delete: those of a rewritten folder that are not written again."""
    return sorted({f for f in published if f.rpartition("/")[0] in folders} - adds.keys())


def _results(scratch: Path, kinds: Sequence[str]) -> pl.LazyFrame:
    """The staged results that hold outputs (not the re-read ones), kind by kind."""
    paths = [
        p
        for kind in kinds
        if kind != "gemma4-reread"
        for p in sorted((scratch / STAGING / kind).glob("*.parquet"))
    ]
    return pl.concat([pl.LazyFrame(schema=RESULT), *map(pl.scan_parquet, paths)], how="diagonal_relaxed")


def _count(published: frozenset[str], folder: str) -> int:
    """How many Parquet files ``folder`` of the release has (at least one)."""
    return max(1, sum(1 for f in published if f.rpartition("/")[0] == folder and f.endswith(".parquet")))


def _write_table(frame: pl.DataFrame, folder: Path, shards: int) -> list[Path]:
    """``frame`` written to ``folder`` in ``shards`` files."""
    return write_stream([frame], frame.height, folder, max(1, math.ceil(frame.height / shards)))


def _rewritten(moved: pl.DataFrame, published: frozenset[str]) -> dict[str, pl.DataFrame]:
    """The ``data/`` folders to rewrite, by name, with the moved rows of each: every Wikipedia one too."""
    by_folder = moved.group_by("source", "language")
    groups = {f"data/{source}/{language}": rows for (source, language), rows in by_folder}
    return {folder: groups.get(folder, moved.clear()) for folder in sorted(groups.keys() | _wiki(published))}


def _wiki(published: frozenset[str]) -> set[str]:
    """The Wikipedia and Wikivoyage folders of ``data/``."""
    prefixes = tuple(f"data/{source}/" for source in leftovers.WIKI)
    return {f.rpartition("/")[0] for f in published if f.startswith(prefixes)}


def _write_data(
    moved: pl.DataFrame, edits: pl.LazyFrame, published: frozenset[str], src: Path, out: Path
) -> dict[str, list[Path]]:
    """Each ``data/<source>/<language>/`` folder with moved rows or edits, rewritten with them, as many files.

    Every Wikipedia and Wikivoyage folder may hold edits, so each is rewritten.
    """
    written = {}
    for folder, rows in _rewritten(moved, published).items():
        local = sorted((src / folder).glob("*.parquet"))
        old = leftovers.applied(pl.scan_parquet(local), edits) if local else rows.clear().lazy()
        frame = merged(old, rows.lazy()).collect()
        written[folder] = _write_table(frame, out / folder, _count(published, folder))
    return written
