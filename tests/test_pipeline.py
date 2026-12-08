from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.pipeline import (
    Generation,
    build_prompts,
    build_rows,
    interpret,
)
from georeset_corpus_assessment.prompt import candidates
from support import CONFIG, make_order


def test_interpret_treats_truncation_as_an_error(legend: Legend) -> None:
    valid = frozenset(c.identifier for c in candidates(legend))
    truncated = interpret(Generation("FINAL: MA211", "length"), valid)
    assert truncated.identifiers == ()
    assert truncated.error == "truncated"


def test_interpret_parses_a_complete_answer(legend: Legend) -> None:
    valid = frozenset(c.identifier for c in candidates(legend))
    answer = interpret(Generation("FINAL: MA211", "stop"), valid)
    assert answer.identifiers == ("MA211",)


def test_build_prompts_keeps_the_sentence_order(legend: Legend) -> None:
    prompts = build_prompts(make_order(2), legend)
    assert [prompt[1]["content"].endswith(f"sentence {i}") for i, prompt in enumerate(prompts)] == [
        True,
        True,
    ]


def test_build_rows_records_gold_prediction_and_run_metadata(legend: Legend) -> None:
    rows = build_rows(
        make_order(1),
        [Generation("FINAL: MA211", "stop")],
        legend,
        CONFIG,
        created_at="2026-01-01T00:00:00+00:00",
    )
    row = rows.row(0, named=True)
    assert row["gold_codes"] == [1101]
    assert row["gold_identifiers"] == ["MA211"]
    assert row["predicted"] == ["MA211"]
    assert row["parse_error"] == ""
    assert row["gpu"] == "A100"
    assert row["engine"] == "fake"
    assert row["model_revision"] == "rev"


def test_build_rows_stores_parse_errors(legend: Legend) -> None:
    rows = build_rows(
        make_order(1),
        [Generation("no answer", "stop")],
        legend,
        CONFIG,
        created_at="t",
    )
    assert rows["parse_error"].to_list() == ["no_final_line"]
