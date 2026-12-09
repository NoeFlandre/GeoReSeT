"""Give every corpus sentence a decision from both rounds: re-read, force or relabel what failed.

Three kinds of failure are repaired, in place, in each round's folder (``labels/<round>/``):

* Gemma answers given without thinking were read as unclosed thinking: their stored outputs are re-read.
* LFM2.5 reasoning that ran out of tokens is closed for the model, which then answers in a few tokens
  (``answer = forced``).
* Texts a round never labelled (Gemma on LFM2.5's failures) or whose finished answer could not be read are
  labelled again; an output that again runs out of tokens is forced the same way.

``answer`` says how each decision was reached: ``reasoned``, ``direct`` or ``forced``.

shard      (GPU job) plan one shard from the Hub, run both rounds, stage its results in a pull request
benchmark  (GPU job) force the benchmark's cut LFM2.5 answers and score them against its labels
"""

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import polars as pl
from georeset_common.tracking import Log, tracked, untracked

from georeset import hub
from georeset.build.release import REPO, TRACKIO_PROJECT
from georeset.label import attach, config, prompt, tokenizer
from georeset.label.engine import SGLangEngine
from georeset.label.parse import (
    GEMMA,
    LFM,
    Decision,
    Failure,
    Markers,
    Verdict,
    parse_forced,
    parse_generation,
)
from georeset.label.records import INPUT_TOO_LONG, Generation
from georeset.label.text import sha256_text
from georeset.label.tokenizer import Encoder
from georeset.label.worker import AsyncEngine, Item, label

# A failed generation whose reasoning was left open: closed for the model, it can still answer.
OPEN = frozenset({Failure.TRUNCATED, Failure.UNCLOSED_THINK})
DECIDED = pl.col("decision").is_in([str(Decision.YES), str(Decision.NO)])
# The kinds of results of the texts v4.0 adds to ``data/`` (``georeset.leftovers``), by round.
LEFTOVER_KINDS = {"lfm25": "lfm25-leftovers", "gemma4": "gemma4-leftovers"}
# The staged result kinds of each round, oldest first: a later failure replaces an earlier one.
KINDS = {
    "lfm25": ("lfm25", LEFTOVER_KINDS["lfm25"], "lfm25-residual"),
    "gemma4": ("gemma4-reread", "gemma4", LEFTOVER_KINDS["gemma4"], "gemma4-residual"),
}
TODO = pl.Schema({"text_sha256": pl.String, "text": pl.String, "reasoning": pl.String})
REREAD = pl.Schema(dict.fromkeys(("text_sha256", "decision", "failure", "answer"), pl.String))
RESULT = pl.Schema(
    {
        "text_sha256": pl.String,
        "raw_output": pl.String,
        "finish_reason": pl.String,
        "generated_tokens": pl.Int64,
        "decision": pl.String,
        "failure": pl.String,
        "answer": pl.String,
    }
)


@dataclass(frozen=True)
class Round:
    """A labelling round as the repair runs it: model, chat template, sampling and thinking markers."""

    name: str
    model: str
    revision: str
    template: Mapping[str, Any]
    engine: Mapping[str, Any]
    sampling: Mapping[str, Any]  # of a text labelled from scratch
    markers: Markers
    forced: Mapping[str, Any] = field(default_factory=lambda: config.FORCED_SAMPLING)


ROUNDS = {
    "lfm25": Round(
        name=attach.CURRENT,
        model=config.MODEL_ID,
        revision=config.MODEL_REVISION,
        template={"enable_thinking": False},
        engine=config.engine_kwargs(),
        # Greedy decoding would give a finished but unreadable answer again: these few texts are sampled.
        sampling=config.LFM_RETRY_SAMPLING,
        markers=LFM,
    ),
    "gemma4": Round(
        name=attach.GEMMA,
        model=config.GEMMA_ID,
        revision=config.GEMMA_REVISION,
        template=config.GEMMA_TEMPLATE,
        engine=config.gemma_engine_kwargs(),
        sampling=config.GEMMA_SAMPLING,
        markers=GEMMA,
    ),
}


def reread(raw: pl.DataFrame, markers: Markers) -> pl.DataFrame:
    """Each stored output (``text_sha256``, ``raw_output``, ``truncated``) parsed again: its verdict."""
    verdicts = [
        parse_generation(out, truncated=cut, markers=markers)
        for out, cut in zip(raw["raw_output"], raw["truncated"], strict=True)
    ]
    labels = [_labels(verdict) for verdict in verdicts]
    return pl.DataFrame(
        [(sha, *rest) for sha, rest in zip(raw["text_sha256"], labels, strict=True)],
        schema=REREAD,
        orient="row",
    )


def failed_texts(unlabelled: pl.LazyFrame) -> pl.LazyFrame:
    """The distinct texts LFM2.5 gave no usable answer for (``status = failed``), keyed by their hash."""
    failed = unlabelled.filter(pl.col("status") == "failed").unique("text", keep="first")
    sha = pl.col("text").map_elements(sha256_text, return_dtype=pl.String)
    return failed.select("text", "failure_reason", text_sha256=sha)


def reasoning(generations: pl.LazyFrame, wanted: pl.LazyFrame) -> pl.LazyFrame:
    """The open reasoning of each wanted text: its first generation that ran out of tokens."""
    cut = generations.filter(pl.col("truncated")).select("text_sha256", reasoning="raw_output")
    return cut.join(wanted.select("text_sha256"), on="text_sha256", how="semi").unique(
        "text_sha256", keep="first"
    )


def todo(texts: pl.LazyFrame, open_reasoning: pl.LazyFrame | None = None) -> pl.LazyFrame:
    """Rows of ``TODO``: each text, with its open reasoning when it has one (that text is only forced)."""
    if open_reasoning is None:
        return texts.select("text_sha256", "text", reasoning=pl.lit(None, pl.String))
    return texts.join(open_reasoning, on="text_sha256", how="left", maintain_order="left").select(
        TODO.names()
    )


def share(frame: pl.LazyFrame, part: int, parts: int) -> pl.LazyFrame:
    """Part ``part`` of ``parts``, by text hash: the same text always lands in the same part."""
    bucket = pl.col("text_sha256").str.slice(0, 8).str.to_integer(base=16) % parts
    return frame.filter(bucket == part)


async def resolve(
    engine: AsyncEngine,
    rows: Sequence[Mapping[str, Any]],
    rnd: Round,
    encode: Encoder,
    *,
    log: Log = untracked,
) -> pl.DataFrame:
    """Rows of ``RESULT`` for rows of ``TODO``: label the texts, then force every reasoning left open."""
    run = _Run(engine, rows, rnd, encode, log)
    outputs = await run.fresh()
    outputs.update(await run.close(outputs))
    records = [_record(row, *outputs[i]) for i, row in enumerate(rows)]
    return pl.DataFrame(records, schema=RESULT, orient="row")


Outputs = dict[int, tuple[Generation, Verdict]]  # row index -> its generation and verdict


class _Run:
    """One ``resolve``: the rows, their rendered prompts, and the round's engine and template."""

    def __init__(
        self, engine: AsyncEngine, rows: Sequence[Mapping[str, Any]], rnd: Round, encode: Encoder, log: Log
    ) -> None:
        self.engine, self.rows, self.rnd, self.encode, self.log = engine, rows, rnd, encode, log
        template = prompt.text()
        self.prompts = [prompt.render(template, row["text"]) for row in rows]

    async def fresh(self) -> Outputs:
        """The rows without a reasoning, labelled from their prompt."""
        fresh = [i for i, row in enumerate(self.rows) if row["reasoning"] is None]
        labelled = await self._label(fresh, self.encode([self.prompts[i] for i in fresh]))
        return {i: (g, _verdict(g, self.rnd.markers)) for i, g in zip(fresh, labelled, strict=True)}

    async def close(self, outputs: Outputs) -> Outputs:
        """Each reasoning left open, closed for the model, and the answer it then gives.

        The output is the whole generation: the reasoning, closed, then the answer, with the tokens of both.
        """
        close = self.rnd.markers.close
        heads = {i: head + close for i, head in _left_open(self.rows, outputs).items()}
        prompts = [self.prompts[i] for i in heads]
        ids = self.encode(prompts, list(heads.values()))
        reasoning = [len(full) - len(bare) for full, bare in zip(ids, self.encode(prompts), strict=True)]
        forced = await self._label(list(heads), ids, self.rnd.forced)
        return {
            i: (
                replace(g, raw_output=head + g.raw_output, generated_tokens=tokens + g.generated_tokens),
                _forced(g, self.rnd.markers),
            )
            for (i, head), g, tokens in zip(heads.items(), forced, reasoning, strict=True)
        }

    async def _label(
        self, indices: Sequence[int], ids: Sequence[list[int]], sampling: Mapping[str, Any] | None = None
    ) -> list[Generation]:
        rows = self.rows
        items = [
            Item(rows[i]["text_sha256"], rows[i]["text"], input_ids)
            for i, input_ids in zip(indices, ids, strict=True)
        ]
        return await label(self.engine, items, sampling=sampling, log=self.log)


def _left_open(rows: Sequence[Mapping[str, Any]], outputs: Outputs) -> dict[int, str]:
    """The reasoning to close of each row: the one it came with, or the one its generation left open."""
    given = {i: row["reasoning"] for i, row in enumerate(rows) if i not in outputs}
    cut = {i: g.raw_output for i, (g, verdict) in outputs.items() if verdict.failure in OPEN}
    return dict(sorted({**given, **cut}.items()))


def _verdict(generation: Generation, markers: Markers) -> Verdict:
    return parse_generation(generation.raw_output, truncated=generation.truncated, markers=markers)


def _forced(generation: Generation, markers: Markers) -> Verdict:
    """The verdict of an answer given after the closed reasoning; a prompt that no longer fits fails."""
    if generation.finish_reason == INPUT_TOO_LONG:
        return _verdict(generation, markers)
    return parse_forced(generation.raw_output)


def _record(row: Mapping[str, Any], generation: Generation, verdict: Verdict) -> tuple[Any, ...]:
    """One row of ``RESULT``."""
    output = (generation.raw_output, generation.finish_reason, generation.generated_tokens)
    return (row["text_sha256"], *output, *_labels(verdict))


def _labels(verdict: Verdict) -> tuple[str | None, ...]:
    """``decision``, ``failure`` and ``answer`` of a verdict, as text."""
    return tuple(
        None if value is None else str(value) for value in (verdict.decision, verdict.failure, verdict.answer)
    )


def work(
    todo_path: Path, out: Path, engine: AsyncEngine, rnd: Round, encode: Encoder, *, log: Log = untracked
) -> int:
    """Resolve the rows of ``todo_path`` and write their results to ``out``; returns the rows still failed."""
    rows = pl.read_parquet(todo_path).to_dicts()
    results = asyncio.run(resolve(engine, rows, rnd, encode, log=log))
    out.parent.mkdir(parents=True, exist_ok=True)
    results.write_parquet(out)
    return results.filter(pl.col("decision") == str(Decision.FAILED)).height


# --- Grid'5000 jobs: the Hub I/O around the functions above ---------------------------------------------

RELEASE = "v3.0"  # the release whose failures are repaired
STAGING = "repair"  # folder of the staging pull request: one file per shard and kind
LEFTOVERS = f"{STAGING}/leftovers"  # the rows, edits and texts to label that v4.0 adds (georeset.leftovers)
# The LFM2.5 generations, at the revisions the corpus card pins: the reasoning of its truncated answers.
GENERATIONS = {
    "NoeFlandre/osm-polygon-website-tag-landuse": "e6524c711ee0033c3cd5990e5fdbbe4b89992dfb",
    "NoeFlandre/osm-polygon-description-tag-landuse": "ce98b328f3c6543800a3d931877b51eb3f0cf768",
    "NoeFlandre/osm-polygon-wikidata-and-wikipedia-landuse": "49307aeb05b6dcc8a5d393f77f59a1e6d13a967a",
}
BENCHMARK = "NoeFlandre/benchmark-llms-landuse-relevance"
BENCHMARK_RUN = "LiquidAI__LFM2.5-2.6B+DSpark-throughput-b16"


def best(results: pl.LazyFrame) -> pl.LazyFrame:
    """One verdict per text across shards and retries: a decided one, else the latest failure."""
    ranked = results.with_row_index("order").sort(DECIDED, "order", descending=[True, True])
    return ranked.unique("text_sha256", keep="first").select("text_sha256", "decision", "failure", "answer")


def undecided(texts: pl.LazyFrame, verdicts: pl.LazyFrame) -> pl.LazyFrame:
    """The ``texts`` (``text_sha256``, ``text``) that no verdict decides: what a residual run labels again."""
    decided = verdicts.filter(DECIDED).select("text_sha256")
    return texts.join(decided, on="text_sha256", how="anti").unique("text_sha256", keep="first")


def staged_name(kind: str, index: int, count: int) -> str:
    """Where shard ``index`` of ``count`` stages one kind of result in the staging pull request."""
    return f"{STAGING}/{kind}/shard-{index:05d}-of-{count:05d}.parquet"


def mine[T](items: Sequence[T], index: int, count: int) -> list[T]:
    """Every ``count``-th item, from ``index``: one shard's files."""
    return list(items[index::count])


def failed_open(failed: pl.LazyFrame, generations: Iterable[pl.LazyFrame]) -> pl.LazyFrame:
    """The open reasoning, in ``generations``, of the texts LFM2.5's answer was cut short for."""
    cut = failed.filter(pl.col("failure_reason") == str(Failure.TRUNCATED))
    none = pl.LazyFrame(schema={"text_sha256": pl.String, "reasoning": pl.String})
    found = [reasoning(frame, cut) for frame in generations]
    return pl.concat([none, *found]).unique("text_sha256", keep="first")


def lfm_todo(failed: pl.LazyFrame, open_reasoning: pl.LazyFrame, index: int, count: int) -> pl.LazyFrame:
    """A shard's LFM2.5 rows: the cut answers whose reasoning it found, and its share of the unreadable."""
    found = todo(failed.join(open_reasoning, on="text_sha256", how="semi"), open_reasoning)
    unreadable = failed.filter(pl.col("failure_reason") != str(Failure.TRUNCATED))
    return pl.concat([found, todo(share(unreadable, index, count))])


def shard(index: int, count: int, pr: int, scratch: Path) -> None:  # pragma: no cover
    """One GPU job: plan this shard from the Hub, run both rounds, stage the results in the pull request."""
    names = {kind: staged_name(kind, index, count) for kind in ("lfm25", "gemma4", "gemma4-reread")}
    if set(names.values()) <= hub.list_files(REPO, hub.Revision(f"refs/pr/{pr}")):
        return
    corpus = hub.revision_of(REPO, RELEASE)
    hub.snapshot(REPO, corpus, scratch / "corpus", ["unlabelled/*"])
    failed = failed_texts(pl.scan_parquet(scratch / "corpus" / "unlabelled" / "*.parquet")).collect().lazy()
    out = scratch / "out"
    out.mkdir(parents=True, exist_ok=True)
    _reread_gemma(corpus, index, count, scratch, out / "reread.parquet")
    open_reasoning = failed_open(failed, _generations(index, count, scratch, failed)).collect()
    lfm_todo(failed, open_reasoning.lazy(), index, count).collect().write_parquet(scratch / "lfm25.parquet")
    todo(share(failed, index, count)).collect().write_parquet(scratch / "gemma4.parquet")
    with tracked(TRACKIO_PROJECT, f"repair {index}/{count}", {"pr": pr}) as log:
        for key in ("lfm25", "gemma4"):
            work_on_gpu(ROUNDS[key], scratch / f"{key}.parquet", out / f"{key}.parquet", log)
    files = {names["lfm25"]: out / "lfm25.parquet", names["gemma4"]: out / "gemma4.parquet"}
    hub.add_to_pr(
        REPO, pr, {**files, names["gemma4-reread"]: out / "reread.parquet"}, f"Repair shard {index}"
    )


def residual(pr: int, scratch: Path) -> None:  # pragma: no cover
    """One GPU job, once every shard is staged: label again what no staged verdict decides, in both rounds."""
    revision = hub.Revision(f"refs/pr/{pr}")
    hub.snapshot(REPO, revision, scratch / "staged", [f"{STAGING}/*"])
    corpus = hub.revision_of(REPO, RELEASE)
    hub.snapshot(REPO, corpus, scratch / "corpus", ["unlabelled/*", "data/*"])
    failed = failed_texts(pl.scan_parquet(scratch / "corpus" / "unlabelled" / "*.parquet")).select(
        "text_sha256", "text"
    )
    reread_failed = staged(scratch / "staged", ("gemma4-reread",)).filter(~DECIDED).select("text_sha256")
    texts = pl.scan_parquet(scratch / "corpus" / "data" / "*" / "*" / "*.parquet").select("text")
    data_texts = texts.with_columns(
        text_sha256=pl.col("text").map_elements(sha256_text, return_dtype=pl.String)
    )
    added = pl.scan_parquet(scratch / "staged" / LEFTOVERS / "texts.parquet").select("text_sha256", "text")
    gemma_texts = pl.concat(
        [
            failed,
            added,
            data_texts.join(reread_failed, on="text_sha256", how="semi").select("text_sha256", "text"),
        ]
    )
    out = scratch / "out"
    files = {}
    with tracked(TRACKIO_PROJECT, "repair residual", {"pr": pr}) as log:
        for key, texts_of in (("lfm25", pl.concat([failed, added])), ("gemma4", gemma_texts)):
            verdicts = staged(scratch / "staged", KINDS[key])
            todo(undecided(texts_of, verdicts)).collect().write_parquet(scratch / f"{key}.parquet")
            work_on_gpu(ROUNDS[key], scratch / f"{key}.parquet", out / f"{key}.parquet", log)
            files[staged_name(f"{key}-residual", 0, 1)] = out / f"{key}.parquet"
    hub.add_to_pr(REPO, pr, files, "Repair residual")


def staged(folder: Path, kinds: Sequence[str]) -> pl.LazyFrame:
    """The staged verdicts of ``kinds`` (in that order, the shards of each in name order), one per text."""
    parts = [
        pl.scan_parquet(path)
        for kind in kinds
        for path in sorted((folder / STAGING / kind).glob("*.parquet"))
    ]
    return best(pl.concat([part.select("text_sha256", "decision", "failure", "answer") for part in parts]))


def _generations(
    index: int, count: int, scratch: Path, failed: pl.LazyFrame
) -> list[pl.LazyFrame]:  # pragma: no cover
    """This shard's generation files, each read for the failed texts' rows, then deleted."""
    wanted = failed.select("text_sha256").collect()
    return [
        _generation_rows(repo, rev, name, scratch, wanted)
        for repo, rev in GENERATIONS.items()
        for name in mine(parquet_files(repo, rev, "generations/"), index, count)
    ]


def parquet_files(repo: str, rev: str, folder: str) -> list[str]:  # pragma: no cover
    """The Parquet files under ``folder`` of the dataset ``repo`` at ``rev``, sorted."""
    files = hub.list_files(repo, hub.Revision(rev))
    return sorted(f for f in files if f.startswith(folder) and f.endswith(".parquet"))


def _generation_rows(
    repo: str, rev: str, name: str, scratch: Path, wanted: pl.DataFrame
) -> pl.LazyFrame:  # pragma: no cover
    """The rows of one generation file for the ``wanted`` texts; the file is deleted once read."""
    hub.PACER.wait()
    path = hub.download(repo, name, rev, scratch / "generations")
    columns = pl.scan_parquet(path).select("text_sha256", "raw_output", "truncated")
    rows = columns.join(wanted.lazy(), on="text_sha256", how="semi").collect()
    path.unlink()
    return rows.lazy()


def _reread_gemma(corpus: str, index: int, count: int, scratch: Path, out: Path) -> None:  # pragma: no cover
    """Gemma's outputs in this shard's raw files, read again: those not answered after thinking."""
    files = parquet_files(REPO, corpus, f"labels/{ROUNDS['gemma4'].name}/raw/")
    parts = [pl.DataFrame(schema=REREAD)]
    for name in mine(files, index, count):
        hub.PACER.wait()
        path = hub.download(REPO, name, corpus, scratch / "raw")
        raw = pl.read_parquet(path, columns=["text_sha256", "raw_output", "truncated"])
        parts.append(reread(raw, GEMMA).filter(pl.col("answer").ne_missing("reasoned")))
        path.unlink()
    pl.concat(parts).write_parquet(out)


def work_on_gpu(rnd: Round, todo_path: Path, out: Path, log: Log = untracked) -> int:  # pragma: no cover
    """``work`` with the round's SGLang engine and chat template; GPU memory is released at the end."""
    encode = tokenizer.chat_encoder(rnd.model, rnd.revision, rnd.template)
    engine = SGLangEngine(rnd.engine, rnd.sampling)
    try:
        return work(todo_path, out, engine, rnd, encode, log=log)
    finally:
        engine.shutdown()


def benchmark_todo(items: pl.DataFrame, predictions: Iterable[Mapping[str, Any]]) -> pl.DataFrame:
    """Rows of ``TODO`` (with ``expected``) for the benchmark answers that ran out of tokens."""
    cut = [(p["item_id"], p["raw_output"], p["expected"]) for p in predictions if p["truncated"]]
    frame = pl.DataFrame(
        cut, schema={"item_id": pl.String, "reasoning": pl.String, "expected": pl.String}, orient="row"
    )
    joined = frame.join(
        items.select("item_id", "language", text="sentence"), on="item_id", maintain_order="left"
    )
    return joined.with_columns(text_sha256=pl.col("item_id"))


def benchmark_report(rows: pl.DataFrame, results: pl.DataFrame) -> dict[str, Any]:
    """How the forced answers compare with the benchmark's labels: count, accuracy, balanced accuracy."""
    joined = rows.join(results.select("text_sha256", "decision"), on="text_sha256")
    right = pl.col("decision") == pl.col("expected")
    recall = joined.group_by("expected").agg(right.mean()).filter(pl.col("expected").is_in(["yes", "no"]))
    return {
        "items": joined.height,
        "failed": joined.filter(pl.col("decision") == str(Decision.FAILED)).height,
        "accuracy": joined.select(right.mean()).item(),
        "balanced_accuracy": recall["decision"].mean(),
        "by_label": dict(recall.iter_rows()),
    }


def benchmark(scratch: Path) -> dict[str, Any]:  # pragma: no cover
    """Force the benchmark's cut LFM2.5 answers on this node's GPU; report how they score (GPU job)."""
    files = hub.list_files(BENCHMARK, hub.revision(BENCHMARK))
    runs = sorted(f for f in files if f.endswith(f"/{BENCHMARK_RUN}.json"))
    items = pl.read_csv(hub.download(BENCHMARK, "data/train.csv", dest=scratch))
    predictions = []
    for name in runs:
        hub.PACER.wait()
        predictions.extend(json.loads(hub.download(BENCHMARK, name, dest=scratch).read_text())["predictions"])
    rows = benchmark_todo(items, predictions)
    rows.select(TODO.names()).write_parquet(scratch / "todo.parquet")
    work_on_gpu(ROUNDS["lfm25"], scratch / "todo.parquet", scratch / "results.parquet")
    return benchmark_report(rows, pl.read_parquet(scratch / "results.parquet"))
