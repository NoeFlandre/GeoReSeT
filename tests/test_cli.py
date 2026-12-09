"""Characterisation of the command line: jobs on Grid'5000 call these commands.

The golden files list every command with its options, defaults and handler, and
what ``finalize`` writes and the root card reads back. A change to either fails
here; an intended change regenerates them with
``GOLDEN_UPDATE=1 pytest tests/test_cli.py``.
"""

import json
from pathlib import Path
from types import FunctionType
from typing import Any

import polars as pl
import pytest
import typer
from typer.core import TyperCommand, TyperGroup, TyperOption
from typer.testing import CliRunner

from georeset_corpus_assessment import cli
from georeset_corpus_assessment.cli.hub_io import hub_token, uploads_of
from georeset_corpus_assessment.cli.runs import variant_of
from georeset_corpus_assessment.legend import load_legend
from georeset_corpus_assessment.pipeline import Generation, build_rows
from georeset_corpus_assessment.workqueue import result_name
from support import CONFIG, make_order
from test_golden import check_golden


def _describe(command: object) -> dict[str, Any]:
    """Return each option of a command, and each subcommand's, as plain data."""
    if isinstance(command, TyperGroup):
        return {
            "commands": {name: {"help": sub.help, **_describe(sub)} for name, sub in command.commands.items()}
        }
    assert isinstance(command, TyperCommand)
    assert isinstance(command.callback, FunctionType)
    context = typer.Context(command)
    options = [param for param in command.params if isinstance(param, TyperOption)]
    described: dict[str, Any] = {
        option.name: {
            "flags": [*option.opts, *option.secondary_opts],
            "required": option.required,
            "default": str(option.default),
            "type": option.display_type(context),
            "metavar": option.metavar,
            "repeated": option.multiple,
            "help": option.help,
        }
        for option in options
        if option.name != "help"
    }
    assert len(options) == len(command.params)
    return {**described, "handler": command.callback.__name__}


def test_command_line_is_unchanged() -> None:
    text = json.dumps(_describe(typer.main.get_command(cli.app)), indent=1, sort_keys=True)
    check_golden("cli.json", text + "\n")


@pytest.mark.parametrize(
    "args",
    [
        ["no-such-command"],
        ["fetch"],  # --root is missing
        ["prepare", "--root", "r", "--round", "r", "--landuse", "maybe"],
        ["photo-root", "--prepared", "p", "--root", "r", "--captioner", "lfm"],  # no --legend
    ],
)
def test_usage_errors_exit_2(args: list[str]) -> None:
    assert CliRunner().invoke(cli.app, args).exit_code == 2


def test_every_command_is_listed_in_help() -> None:
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    listed = CliRunner().invoke(cli.app, ["--help"]).output
    assert all(name in listed for name in group.commands)


def _root(tmp_path: Path, legend_table: pl.DataFrame, record: dict[str, Any]) -> Path:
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
    tmp_path: Path, legend_table: pl.DataFrame, name: str, record: dict[str, Any]
) -> None:
    root = _root(tmp_path, legend_table, record)
    result = CliRunner().invoke(cli.app, ["finalize", "--root", str(root)])
    assert result.exit_code == 0, result.output
    final = root / "final"
    check_golden(f"finalize_{name}.md", (final / "README.md").read_text())
    check_golden(f"finalize_{name}.json", (final / "summary.json").read_text())
    variant = variant_of(root)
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

    (upload,) = uploads_of([path], tmp_path)

    assert upload.path_in_repo == "eunis/photos/gemma/landscape/metrics.parquet"


def test_the_entry_point_runs_the_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["georeset-assess", "--help"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    assert "Usage: georeset-assess" in capsys.readouterr().out


def test_the_token_comes_from_the_environment_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "missing"))
    assert hub_token() == "from-env"


def test_the_token_file_is_hf_token_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "token").write_text("from-file\n")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    assert hub_token() == "from-file"


def test_the_token_file_defaults_to_the_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".hf_token").write_text("from-home\n")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hub_token() == "from-home"
