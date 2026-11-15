import io
import json
import sys

import pytest

from g5k_dispatch import cli

YAML = "name: tr\npending: p\njob: j\nready: r\nsites: []\n"


def test_free_gpus_prints_the_counts_of_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    cli.main(["free-gpus", "--site", "nancy"])
    assert json.loads(capsys.readouterr().out) == {"site": "nancy", "free": {}}


def test_run_builds_a_dispatcher_from_the_config(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text(YAML, encoding="utf-8")
    seen = []
    monkeypatch.setattr(cli.Dispatcher, "run", lambda self: seen.append(self))
    cli.main(["run", str(path), "--dry-run"])
    cli.main(["run", str(path), "--state", str(tmp_path / "s.json")])
    assert [(d.config.name, d.state_file, d.dry_run) for d in seen] == [
        ("tr", cli.STATE_DIR / "tr.json", True),
        ("tr", tmp_path / "s.json", False),
    ]


def _help(argv, capsys):
    with pytest.raises(SystemExit):
        cli.main(argv)
    return " ".join(capsys.readouterr().out.split())


def test_help_names_the_program_and_explains_every_option(capsys):
    top = _help(["--help"], capsys)
    assert top.startswith("usage: g5k-dispatch [-h] {run,free-gpus}")
    assert "run keep jobs running until the project reports nothing pending" in top
    assert "free-gpus count free GPUs from oarnodes output on stdin" in top
    run = _help(["run", "--help"], capsys)
    assert "--dry-run one cycle, print placements only" in run
    assert "--state STATE state file (default: ~/.cache/g5k-dispatch/<name>.json)" in run


@pytest.mark.parametrize("argv", [[], ["free-gpus"]])
def test_a_command_and_the_site_are_required(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert "required" in capsys.readouterr().err
