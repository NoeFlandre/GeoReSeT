"""Characterisation of the command line: jobs on Grid'5000 call these commands.

The golden files list every command with its options, defaults and handler, and
what ``finalize`` writes and the root card reads back. A change to either fails
here; an intended change regenerates them with
``GOLDEN_UPDATE=1 pytest tests/test_cli.py``.
"""

import argparse
import json
from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment import cli
from georeset_corpus_assessment.legend import load_legend
from georeset_corpus_assessment.pipeline import Generation, build_rows
from georeset_corpus_assessment.workqueue import result_name
from support import CONFIG, make_order
from test_golden import check_golden


def _describe(parser: argparse.ArgumentParser) -> dict:
    """Return each option of a parser, and each subcommand's, as plain data."""
    described: dict = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {choice.dest: choice.help for choice in action._choices_actions}
            described["commands"] = {
                name: {"help": helps[name], **_describe(sub)} for name, sub in action.choices.items()
            }
        elif not isinstance(action, argparse._HelpAction):
            described[action.dest] = {
                "flags": action.option_strings,
                "required": action.required,
                "default": str(action.default),
                "type": getattr(action.type, "__name__", None),
                "choices": list(action.choices) if action.choices else None,
                "nargs": action.nargs,
                "help": action.help,
            }
    handler = parser.get_default("handler")
    if handler is not None:
        described["handler"] = handler.__name__
    return described


def test_command_line_is_unchanged() -> None:
    text = json.dumps(_describe(cli._build_parser()), indent=1, sort_keys=True)
    check_golden("cli.json", text + "\n")


def _root(tmp_path: Path, legend_table: pl.DataFrame, record: dict) -> Path:
    """Return a run root whose answers are collected and ready to finalize."""
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    # The card scores the first 1,000 answers: a hit, a truncated answer, a miss.
    answers = [
        Generation("FINAL: MA211", "stop"),
        Generation("x", "length"),
        Generation("nothing", "stop"),
    ]
    rows = build_rows(
        make_order(1000),
        answers * 333 + answers[:1],
        load_legend(legend_table),
        CONFIG,
        "t",
    )
    rows.write_parquet(root / "results" / result_name(0))
    rows.select("id", "text").write_parquet(root / "pool.parquet")
    make_order(1000).write_parquet(root / "order.parquet")
    rows.select("id", source=pl.lit("wikipedia")).write_parquet(root / "sources.parquet")
    legend_table.write_parquet(root / "legend.parquet")
    (root / "variant.json").write_text(json.dumps(record), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("name", "record"),
    [
        ("landuse", {"landuse": "no", "round": "gemma4-e4b-p2fb4856"}),
        (
            "photo",
            {
                "landuse": "photos",
                "unit": "photo",
                "captioner": "lfm",
                "task": "worldcover",
                "folder": "worldcover/photos/lfm",
                "source_revision": "abcdef0123",
            },
        ),
    ],
)
def test_finalize_writes_the_card_the_root_card_reads(
    tmp_path: Path, legend_table: pl.DataFrame, name: str, record: dict
) -> None:
    root = _root(tmp_path, legend_table, record)
    assert cli.main(["finalize", "--root", str(root)]) == 0
    final = root / "final"
    check_golden(f"finalize_{name}.md", (final / "README.md").read_text())
    check_golden(f"finalize_{name}.json", (final / "summary.json").read_text())
    variant = cli._variant(root)
    described = {
        key: value for key, value in vars(variant).items() if key not in {"metrics", "summary", "breakdown"}
    }
    assert variant.breakdown is not None
    level_one = variant.breakdown.by_source.filter(pl.col("level") == 1)
    assert level_one["texts"].sum() == 1000
    check_golden(f"variant_{name}.txt", f"{described}\n{variant.prefix}\n")


def test_uploads_are_placed_at_their_path_in_the_dataset(tmp_path: Path) -> None:
    path = tmp_path / "eunis" / "photos" / "gemma" / "landscape" / "metrics.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"table")

    (upload,) = cli._uploads([path], tmp_path)

    assert upload.path_in_repo == "eunis/photos/gemma/landscape/metrics.parquet"
