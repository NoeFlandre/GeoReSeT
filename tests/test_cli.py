import io
import json
import sys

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
