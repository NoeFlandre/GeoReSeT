import asyncio

import polars as pl

from georeset.label import attach, config, prompt, repair
from georeset.label.engine import ContextLengthExceededError
from georeset.label.parse import GEMMA
from georeset.label.text import sha256_text

from .fakes import FakeEngine, completion


class Encoder:
    """Stand-in tokenizer: each rendered prompt is one token id, each word of what follows it one more."""

    def __init__(self):
        self.ids = {}

    def __call__(self, prompts, after=None):
        tails = after if after is not None else [""] * len(prompts)
        return [
            [self.ids.setdefault(p + t, len(self.ids)), *[0] * len(t.split())]
            for p, t in zip(prompts, tails, strict=True)
        ]

    def key(self, text, tail=""):
        return tuple(self([prompt.render(prompt.text(), text)], [tail])[0])


def truncated(text):
    return {"text": text, "meta_info": {"finish_reason": {"type": "length"}, "completion_tokens": 4096}}


def row(text, reasoning=None):
    return {"text_sha256": sha256_text(text), "text": text, "reasoning": reasoning}


def resolve(engine, rows, rnd, encode):
    return asyncio.run(repair.resolve(engine, rows, rnd, encode)).to_dicts()


def test_stored_outputs_are_read_again_with_the_round_s_markers():
    raw = pl.DataFrame(
        {
            "text_sha256": ["a", "b", "c", "d"],
            "raw_output": ["no", "<|channel>thought\nfields<channel|>yes", "<|channel>thought\nhm", "no"],
            "truncated": [False, False, False, True],
        }
    )
    assert repair.reread(raw, GEMMA).rows() == [
        ("a", "no", None, "direct"),
        ("b", "yes", None, "reasoned"),
        ("c", "failed", "unclosed_think", None),
        ("d", "failed", "truncated", None),
    ]


def test_failed_texts_are_the_distinct_texts_lfm_could_not_label():
    unlabelled = pl.LazyFrame(
        {
            "text": ["Forest.", "Forest.", "Page.", "Lake."],
            "status": ["failed", "failed", "unsplit", "failed"],
            "failure_reason": ["truncated", "truncated", None, "no_label"],
        }
    )
    texts = repair.failed_texts(unlabelled).collect().sort("text")
    assert texts.rows() == [
        ("Forest.", "truncated", sha256_text("Forest.")),
        ("Lake.", "no_label", sha256_text("Lake.")),
    ]


def test_reasoning_is_the_first_cut_generation_of_each_wanted_text():
    generations = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "b", "c"],
            "raw_output": ["first", "second", "done", "other"],
            "truncated": [True, True, False, True],
        }
    )
    wanted = pl.LazyFrame({"text_sha256": ["a", "b"]})
    assert repair.reasoning(generations, wanted).collect().rows() == [("a", "first")]


def test_todo_carries_the_reasoning_of_the_texts_that_have_one():
    texts = pl.LazyFrame({"text_sha256": ["a", "b"], "text": ["A.", "B."]})
    open_reasoning = pl.LazyFrame({"text_sha256": ["b"], "reasoning": ["hm"]})
    assert repair.todo(texts, open_reasoning).collect().rows() == [("a", "A.", None), ("b", "B.", "hm")]
    assert repair.todo(texts).collect().schema == repair.TODO


def test_shares_split_the_texts_by_hash_without_overlap():
    frame = pl.LazyFrame({"text_sha256": [sha256_text(str(i)) for i in range(50)]})
    parts = [set(repair.share(frame, k, 3).collect()["text_sha256"]) for k in range(3)]
    assert set.union(*parts) == set(frame.collect()["text_sha256"])
    assert sum(len(p) for p in parts) == 50
    assert all(parts)


def test_open_reasoning_is_closed_and_the_model_only_answers():
    encode = Encoder()
    rnd = repair.ROUNDS["lfm25"]
    engine = FakeEngine({encode.key("Forest.", "I weigh it</think>"): completion("yes", tokens=1)})
    (result,) = resolve(engine, [row("Forest.", "I weigh it")], rnd, encode)
    assert result == {
        "text_sha256": sha256_text("Forest."),
        "raw_output": "I weigh it</think>yes",
        "finish_reason": "stop",
        "generated_tokens": 3 + 1,  # the reasoning (closed), then the answer
        "decision": "yes",
        "failure": None,
        "answer": "forced",
    }
    assert engine.samplings == [config.FORCED_SAMPLING]


def test_a_text_is_labelled_and_forced_only_if_its_reasoning_runs_out():
    encode = Encoder()
    rnd = repair.ROUNDS["gemma4"]
    cut = "<|channel>thought\nlong"
    engine = FakeEngine(
        {
            encode.key("Forest."): completion("no"),
            encode.key("Lake."): truncated(cut),
            encode.key("Lake.", cut + "<channel|>"): completion("yes"),
        }
    )
    forest, lake = resolve(engine, [row("Forest."), row("Lake.")], rnd, encode)
    assert (forest["decision"], forest["answer"]) == ("no", "direct")
    assert (lake["decision"], lake["answer"], lake["raw_output"]) == ("yes", "forced", cut + "<channel|>yes")
    assert lake["generated_tokens"] == 2 + 3  # two words of reasoning, three of answer
    assert engine.samplings == [None, None, config.FORCED_SAMPLING]


def test_a_forced_answer_that_cannot_be_read_stays_failed():
    encode = Encoder()
    engine = FakeEngine({encode.key("Forest.", "hm</think>"): completion("maybe")})
    (result,) = resolve(engine, [row("Forest.", "hm")], repair.ROUNDS["lfm25"], encode)
    assert (result["decision"], result["failure"], result["answer"]) == ("failed", "no_label", None)


def test_a_reasoning_too_long_to_close_fails_as_too_long():
    encode = Encoder()
    engine = FakeEngine({encode.key("Forest.", "hm</think>"): ContextLengthExceededError(9, 8)})
    (result,) = resolve(engine, [row("Forest.", "hm")], repair.ROUNDS["lfm25"], encode)
    assert (result["decision"], result["failure"]) == ("failed", "input_too_long")


def test_rounds_are_the_published_folders():
    assert (repair.ROUNDS["lfm25"].name, repair.ROUNDS["gemma4"].name) == (attach.CURRENT, attach.GEMMA)


def test_work_writes_the_results_and_counts_what_is_still_failed(tmp_path):
    encode = Encoder()
    pl.DataFrame([row("Forest."), row("Lake.")], schema=repair.TODO).write_parquet(tmp_path / "todo.parquet")
    engine = FakeEngine(
        {encode.key("Forest."): completion("x</think>yes"), encode.key("Lake."): completion("x</think>?")}
    )
    failed = repair.work(
        tmp_path / "todo.parquet", tmp_path / "out" / "r.parquet", engine, repair.ROUNDS["lfm25"], encode
    )
    assert failed == 1
    assert pl.read_parquet(tmp_path / "out" / "r.parquet")["decision"].to_list() == ["yes", "failed"]


def test_each_shard_stages_one_file_per_kind_and_takes_every_count_th_file():
    assert repair.staged_name("lfm25", 3, 64) == "repair/lfm25/shard-00003-of-00064.parquet"
    assert repair.mine(list("abcdefg"), 1, 3) == ["b", "e"]


def failed():
    return pl.LazyFrame(
        {
            "text": ["Forest.", "Lake.", "Field."],
            "failure_reason": ["truncated", "truncated", "no_label"],
            "text_sha256": ["a", "b", "c"],
        }
    )


def test_open_reasoning_is_found_across_files_for_the_cut_texts_only():
    files = [
        pl.LazyFrame(
            {"text_sha256": ["a", "c"], "raw_output": ["cut a", "cut c"], "truncated": [True, True]}
        ),
        pl.LazyFrame({"text_sha256": ["a"], "raw_output": ["again"], "truncated": [True]}),
    ]
    assert repair.failed_open(failed(), files).collect().rows() == [("a", "cut a")]
    assert repair.failed_open(failed(), []).collect().height == 0


def test_a_shard_forces_what_it_found_and_relabels_its_share_of_the_unreadable():
    found = pl.LazyFrame({"text_sha256": ["a"], "reasoning": ["cut a"]})
    rows = {k: repair.lfm_todo(failed(), found, k, 2).collect().sort("text_sha256").rows() for k in range(2)}
    share = 0 if repair.share(pl.LazyFrame({"text_sha256": ["c"]}), 0, 2).collect().height else 1
    assert rows[share] == [("a", "Forest.", "cut a"), ("c", "Field.", None)]
    assert rows[1 - share] == [("a", "Forest.", "cut a")]


def test_the_benchmark_s_cut_answers_are_scored_against_their_labels():
    items = pl.DataFrame({"item_id": ["i", "j", "k"], "language": ["fr"] * 3, "sentence": ["A", "B", "C"]})
    predictions = [
        {"item_id": "i", "raw_output": "cut", "expected": "yes", "truncated": True},
        {"item_id": "j", "raw_output": "cut", "expected": "no", "truncated": True},
        {"item_id": "k", "raw_output": "done</think>no", "expected": "no", "truncated": False},
    ]
    rows = repair.benchmark_todo(items, predictions)
    assert rows.select(repair.TODO.names()).rows() == [("i", "A", "cut"), ("j", "B", "cut")]
    results = pl.DataFrame({"text_sha256": ["i", "j"], "decision": ["yes", "yes"]})
    assert repair.benchmark_report(rows, results) == {
        "items": 2,
        "failed": 0,
        "accuracy": 0.5,
        "balanced_accuracy": 0.5,
        "by_label": {"no": 0.0, "yes": 1.0},
    }


def test_best_prefers_a_decided_verdict_then_the_latest_failure():
    results = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "b", "b", "c"],
            "decision": ["failed", "yes", "failed", "failed", "no"],
            "failure": ["truncated", None, "truncated", "no_label", None],
            "answer": [None, "forced", None, None, "direct"],
        }
    )
    assert repair.best(results).collect().sort("text_sha256").rows() == [
        ("a", "yes", None, "forced"),
        ("b", "failed", "no_label", None),
        ("c", "no", None, "direct"),
    ]


def test_undecided_texts_are_those_no_verdict_decides(tmp_path):
    texts = pl.LazyFrame({"text_sha256": ["a", "b", "c", "c"], "text": ["A", "B", "C", "C"]})
    verdicts = pl.LazyFrame({"text_sha256": ["a", "b"], "decision": ["yes", "failed"]})
    assert repair.undecided(texts, verdicts).collect().sort("text_sha256").rows() == [("b", "B"), ("c", "C")]


def test_staged_verdicts_are_read_kind_by_kind_and_reduced_to_the_best(tmp_path):
    for kind, decision in (("gemma4-reread", "failed"), ("gemma4", "yes")):
        folder = tmp_path / "repair" / kind
        folder.mkdir(parents=True)
        frame = {
            "text_sha256": ["a"],
            "decision": [decision],
            "failure": [None],
            "answer": ["direct"],
            "x": [1],
        }
        pl.DataFrame(frame).write_parquet(folder / "shard-00000-of-00001.parquet")
    assert repair.staged(tmp_path, repair.KINDS["gemma4"]).collect().rows() == [("a", "yes", None, "direct")]
