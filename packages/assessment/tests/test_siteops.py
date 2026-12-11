import json
from pathlib import Path

import pytest

from georeset_corpus_assessment.siteops import execute, parse_names, parse_numbers
from georeset_corpus_assessment.workqueue import claim, snapshot


def jobs() -> str:
    return json.dumps({"7": {"name": "gr-w-gres.gr-eval", "state": "Running"}})


def test_parsers_ignore_empty_parts() -> None:
    assert parse_numbers("1,2,") == [1, 2]
    assert parse_numbers("") == []
    assert parse_names("7,,8") == ["7", "8"]


def test_commands_change_the_queue_and_report(tmp_path: Path) -> None:
    assert execute(tmp_path, "enqueue", "1,2,3", jobs) == {"enqueued": [1, 2, 3]}
    assert execute(tmp_path, "dequeue", "3", jobs) == {"dequeued": [3]}
    claim(tmp_path, "7", 1)
    report = execute(tmp_path, "snapshot", "", jobs)
    assert report["queue"] == [2]
    assert report["claimed"] == {"7": [1]}
    assert report["outbox"] == []
    assert report["jobs"] == json.loads(jobs())
    assert execute(tmp_path, "release", "7", jobs) == {"released": {"7": [1]}}
    assert snapshot(tmp_path).queue == frozenset({1, 2})


def test_snapshot_without_oarstat_output_has_no_jobs(tmp_path: Path) -> None:
    assert execute(tmp_path, "snapshot", "", lambda: " ")["jobs"] == {}


def test_unknown_commands_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown command"):
        execute(tmp_path, "explode", "", jobs)
