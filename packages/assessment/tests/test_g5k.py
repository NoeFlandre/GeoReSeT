import json
from pathlib import Path

from georeset_corpus_assessment.controller import Job
from georeset_corpus_assessment.g5k import (
    CommandError,
    Grid,
    apply_items,
    home_relative,
)


class FakeRunner:
    def __init__(self, answers: dict[str, str] | None = None, *, fail: bool = False) -> None:
        self.answers = answers or {}
        self.fail = fail
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str]) -> str:
        self.commands.append(command)
        if self.fail:
            msg = "refused"
            raise CommandError(msg)
        for key, answer in self.answers.items():
            if key in command[-1]:
                return answer
        return "{}"


def test_view_parses_the_site_snapshot() -> None:
    snapshot = {
        "queue": [1],
        "claimed": {"7": [2]},
        "outbox": [3],
        "jobs": {"7": {"name": "gr-w-gres.gr-eval", "state": "Running"}},
    }
    runner = FakeRunner({"snapshot": json.dumps(snapshot)})
    found = Grid(runner).view("nancy")
    assert found.queue == frozenset({1})
    assert found.claimed == {"7": frozenset({2})}
    assert found.jobs == (Job(7, "gres", "Running"),)
    assert runner.commands[0][:2] == ["ssh", "nancy.grid5000.fr"]
    assert "siteops gr-eval snapshot" in runner.commands[0][2]


def test_submit_reports_success_and_refusal() -> None:
    accepted = FakeRunner({"oarsub": "OAR_JOB_ID=12"})
    assert Grid(accepted).submit("rennes", "abacus27")
    command = accepted.commands[0][2]
    assert "-q abaca" in command
    assert "gr-w-abacus27.gr-eval" in command
    assert "cluster=" in command
    assert "-O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out" in command
    assert "-E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err" in command
    assert not Grid(FakeRunner({"oarsub": "error"})).submit("rennes", "abacus27")
    assert not Grid(FakeRunner(fail=True)).submit("rennes", "abacus27")


def test_cancel_collect_and_item_moves_build_commands(tmp_path: Path) -> None:
    runner = FakeRunner()
    grid = Grid(runner)
    grid.cancel("sophia", [1, 2])
    grid.collect("sophia", tmp_path)
    apply_items(grid, "sophia", "enqueue", [])
    apply_items(grid, "sophia", "enqueue", [4, 5])
    assert runner.commands[0][2] == "oardel 1 2"
    assert runner.commands[1][-2:] == [
        "sophia.grid5000.fr:gr-eval/outbox/",
        f"{tmp_path}/",
    ]
    assert runner.commands[2][2].endswith("enqueue 4,5")
    assert len(runner.commands) == 3


def test_workers_of_a_pool_root_read_that_root() -> None:
    accepted = FakeRunner({"oarsub": "OAR_JOB_ID=12"})
    assert Grid(accepted, root="gr-eval-no").submit("rennes", "abacus27")
    command = accepted.commands[0][2]
    assert "GR_ROOT=gr-eval-no bash gr-eval-no/code/scripts/g5k/worker.sh" in command


def test_home_relative_gives_the_root_the_sites_use() -> None:
    assert home_relative(Path("/home/u/gr-eval-no"), Path("/home/u")) == "gr-eval-no"
