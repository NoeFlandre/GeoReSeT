import polars as pl

from georeset import repair_release as rr
from georeset.label.text import sha256_text


def test_keyed_adds_the_hash_of_the_text():
    assert rr.keyed(pl.LazyFrame({"text": ["Forest."]})).collect()["text_sha256"].to_list() == [
        sha256_text("Forest.")
    ]


def test_decisions_keep_old_rows_replace_repaired_ones_and_add_the_moved_rows():
    old = pl.LazyFrame(
        {
            "id": ["1", "2", "3"],
            "text_sha256": ["a", "b", "b"],
            "decision": ["yes", "failed", "failed"],
            "failure": [None, "unclosed_think", "unclosed_think"],
        }
    )
    moved = pl.LazyFrame(
        {"id": ["4", "5"], "text_sha256": ["c", "d"], "failure_reason": ["truncated", "truncated"]}
    )
    verdicts = pl.LazyFrame(
        {
            "text_sha256": ["b", "c"],
            "decision": ["no", "yes"],
            "failure": [None, None],
            "answer": ["direct", "direct"],
        }
    )
    assert rr.decisions(old, moved, verdicts).collect().rows() == [
        ("1", "a", "yes", None, "reasoned"),
        ("2", "b", "no", None, "direct"),
        ("3", "b", "no", None, "direct"),
        ("4", "c", "yes", None, "direct"),
        ("5", "d", "failed", "truncated", None),
    ]


def unlabelled():
    return pl.LazyFrame(
        {
            "id": ["1", "2"],
            "text": ["Forest.", "Whole page."],
            "status": ["failed", "unsplit"],
            "failure_reason": ["truncated", None],
            "region": ["a", "a"],
        }
    )


def test_failed_rows_move_to_data_without_their_status():
    assert rr.moved_rows(unlabelled()).collect().rows() == [("1", "Forest.", "a")]


def test_rows_joining_anew_are_the_failed_the_new_and_the_edited_kept_ones():
    failed = pl.LazyFrame(
        {"id": ["1"], "text": ["Forest."], "failure_reason": ["truncated"], "source": ["website"], "x": [0]}
    )
    new = pl.LazyFrame({"id": ["2"], "text": ["fishpond"], "source": ["osm_description"], "x": [0]})
    edits = pl.LazyFrame(
        {"id": ["3", "4"], "source": ["wikipedia"] * 2, "text": ["A lake.", "1990"], "kept": [True, False]}
    )
    assert rr.joining(failed, new, edits).collect().rows() == [
        ("1", "Forest.", "truncated", "website"),
        ("2", "fishpond", None, "osm_description"),
        ("3", "A lake.", None, "wikipedia"),
    ]


def test_moved_rows_go_to_the_end_of_their_region():
    folder = pl.LazyFrame({"id": ["1", "2", "3"], "region": ["a", "a", "b"]})
    moved = pl.LazyFrame({"id": ["9", "8"], "region": ["b", "a"]})
    assert rr.merged(folder, moved).collect()["id"].to_list() == ["1", "2", "8", "3", "9"]


def test_raw_rows_are_the_last_output_of_each_text_cut_off_only_when_it_still_failed_so():
    results = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "b"],
            "raw_output": ["x", "y</think>no", "long"],
            "finish_reason": ["stop", "stop", "length"],
            "generated_tokens": [1, 9, 4096],
            "decision": ["failed", "no", "failed"],
            "failure": ["no_label", None, "truncated"],
            "answer": [None, "reasoned", None],
        }
    )
    assert rr.raw_rows(results).collect().rows() == [
        ("a", "y</think>no", "stop", False, 9),
        ("b", "long", "length", True, 4096),
    ]


def test_rewritten_raw_drops_the_repaired_texts_and_takes_lfm_s_tokens_from_upstream():
    old = pl.LazyFrame(
        {
            "group": ["wiki"] * 3,
            "text_sha256": ["a", "b", "c"],
            "raw_output": ["</think>yes", "</think>no", "</think>?"],
            "finish_reason": ["stop"] * 3,
            "truncated": [False] * 3,
        }
    )
    upstream = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "a", "b"],
            "raw_output": ["cut", "</think>yes", "</think>yes", "</think>no"],
            "generated_tokens": [4096, 12, 12, 7],
        }
    )
    tokens = rr.output_tokens(upstream)
    rows = rr.rewritten(old, pl.LazyFrame({"text_sha256": ["c"]}), tokens).collect()
    assert rows.columns == rr.RAW
    assert rows.select("text_sha256", "generated_tokens").rows() == [("a", 12), ("b", 7)]


def test_rewritten_raw_keeps_gemma_s_own_tokens():
    old = pl.LazyFrame(
        {
            "text_sha256": ["a"],
            "raw_output": ["no"],
            "finish_reason": ["stop"],
            "truncated": [False],
            "generated_tokens": [2],
        }
    )
    replaced = pl.LazyFrame(schema={"text_sha256": pl.String})
    assert rr.rewritten(old, replaced).collect().rows() == [("a", "no", "stop", False, 2)]


def test_gpu_hours_sum_each_job_s_first_to_last_output_across_files():
    generations = pl.LazyFrame(
        {
            "site": ["nancy", "nancy", "nancy", "lyon"],
            "oar_job_id": ["1", "1", "2", "1"],
            "created_at": [
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T02:00:00+00:00",
                "2026-01-01T05:00:00+00:00",
                "2026-01-01T00:30:00+00:00",
            ],
        }
    )
    first, second = rr.job_spans(generations[:2]), rr.job_spans(generations[2:])
    assert rr.gpu_hours(pl.concat([first, second])) == 2.0


def test_agreement_counts_rows_against_their_text_parsed_again():
    decisions = pl.LazyFrame(
        {
            "id": ["1", "2", "3", "4"],
            "text_sha256": ["a", "a", "b", "c"],
            "decision": ["yes", "yes", "no", "no"],
        }
    )
    parsed = pl.LazyFrame({"text_sha256": ["a", "b"], "decision": ["yes", "failed"]})
    assert rr.agreement(decisions, parsed) == {
        "rows": 4,
        "parsed": 3,
        "agree": 2,
        "disagree": 1,
        "missing": 1,
    }


def test_models_agreement_compares_the_rounds_where_both_decide():
    lfm = pl.LazyFrame({"id": ["1", "2", "3", "4"], "decision": ["yes", "no", "failed", "yes"]})
    gemma = pl.LazyFrame({"id": ["1", "2", "3", "4"], "decision": ["yes", "yes", "no", "failed"]})
    assert rr.models_agreement(lfm, gemma) == {
        "rows": 4,
        "both_decided": 2,
        "agree": 1,
        "disagree": 1,
        "lfm_failed": 1,
        "gemma_failed": 1,
    }


def test_results_read_the_staged_outputs_kind_by_kind_but_not_the_rereads(tmp_path):
    for kind, sha in (("gemma4", "a"), ("gemma4-reread", "b"), ("gemma4-residual", "c")):
        (tmp_path / "repair" / kind).mkdir(parents=True)
        pl.DataFrame({"text_sha256": [sha]}).write_parquet(
            tmp_path / "repair" / kind / "shard-00000-of-00001.parquet"
        )
    kinds = ("gemma4-reread", "gemma4", "gemma4-residual")
    assert rr._results(tmp_path, kinds).collect()["text_sha256"].to_list() == ["a", "c"]


def test_results_of_a_round_with_nothing_staged_are_none(tmp_path):
    assert rr.raw_rows(rr._results(tmp_path, ("lfm25",))).collect().height == 0


def test_failed_outputs_keep_the_last_output_of_each_failed_text_whatever_the_failure():
    generations = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "b", "c"],
            "raw_output": ["<think>x", "<think>y", "yes", "<think>z"],
            "finish_reason": ["length", "length", "stop", "length"],
            "truncated": [True, True, False, True],
            "generated_tokens": [10, 12, 3, 9],
            "created_at": [
                "2026-01-02T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            ],
        }
    )
    failed = pl.Series(["a", "b"])
    assert rr.failed_outputs(generations, failed).collect().sort("text_sha256").rows() == [
        ("a", "<think>x", "length", True, 10),
        ("b", "yes", "stop", False, 3),
    ]


def test_new_raw_holds_the_earlier_outputs_and_the_repairs_which_win():
    def raw(shas: list[str], output: str) -> pl.DataFrame:
        return pl.DataFrame({"text_sha256": shas, "raw_output": [output] * len(shas)})

    repaired, earlier = raw(["b", "c"], "repair"), raw(["a", "b"], "earlier")
    assert rr.new_raw(repaired, earlier).rows() == [("a", "earlier"), ("b", "repair"), ("c", "repair")]
    assert rr.new_raw(repaired, None).equals(repaired)


def test_count_is_the_folders_parquet_files_and_at_least_one():
    published = frozenset({"data/w/fr/train-0.parquet", "data/w/fr/train-1.parquet", "data/w/fr/x.json"})
    assert (rr._count(published, "data/w/fr"), rr._count(published, "data/w/de")) == (2, 1)


TRANSLATED = {
    "text_en": "t",
    "translation": "nllb",
    "translation_language": "fra_Latn",
    "translation_flags": [[]],
}


def _folder(path, source, texts, regions):
    path.mkdir(parents=True)
    n = len(texts)
    rows = {"id": [f"{source}{i}" for i in range(n)], "source": [source] * n, "language": ["fr"] * n}
    columns = {**rows, "region": regions, "text": texts, **{k: v * n for k, v in TRANSLATED.items()}}
    pl.DataFrame(columns).write_parquet(path / "train-00000-of-00001.parquet")


def test_write_data_rewrites_each_folder_with_its_moved_rows_or_edits_in_as_many_files(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _folder(src / "data/website/fr", "website", ["1", "2"], ["a", "b"])
    _folder(src / "data/wikipedia/fr", "wikipedia", ["[ edit ] A lake.", "[ edit ] 1990"], ["a", "a"])
    moved = pl.DataFrame(
        {
            "id": ["m1", "m2"],
            "source": ["website", "website"],
            "language": ["fr", "de"],
            "region": ["a", "a"],
            "text": ["3", "4"],
            **{k: v * 2 for k, v in TRANSLATED.items()},
        }
    )
    edits = pl.LazyFrame(
        {
            "id": ["wikipedia0", "wikipedia1"],
            "source": ["wikipedia"] * 2,
            "text": ["A lake.", "1990"],
            "kept": [True, False],
        }
    )
    published = frozenset(
        {"data/website/fr/a.parquet", "data/website/fr/b.parquet", "data/wikipedia/fr/a.parquet"}
    )
    written = rr._write_data(moved, edits, published, src, out)
    assert {folder: len(paths) for folder, paths in written.items()} == {
        "data/website/de": 1,
        "data/website/fr": 2,
        "data/wikipedia/fr": 1,
    }
    assert pl.read_parquet(written["data/website/fr"])["text"].to_list() == ["1", "3", "2"]
    wiki = pl.read_parquet(written["data/wikipedia/fr"])
    assert wiki.select("text", "text_en").rows() == [("A lake.", None)]


def test_decisions_hold_a_moved_row_once_even_when_the_round_had_it():
    old = pl.LazyFrame({"id": ["4"], "text_sha256": ["c"], "decision": ["failed"], "failure": ["truncated"]})
    moved = pl.LazyFrame({"id": ["4"], "text_sha256": ["c"], "failure_reason": ["truncated"]})
    empty = pl.LazyFrame(schema=dict.fromkeys(("text_sha256", "decision", "failure", "answer"), pl.String))
    assert rr.decisions(old, moved, empty).collect()["id"].to_list() == ["4"]


def test_deletes_are_the_files_of_rewritten_folders_not_written_again(tmp_path):
    published = frozenset({"data/w/fr/train-0.parquet", "data/w/fr/x.parquet", "data/w/de/a.parquet"})
    adds = {"data/w/fr/train-0.parquet": tmp_path}
    assert rr.deletes(published, ["data/w/fr"], adds) == ["data/w/fr/x.parquet"]
