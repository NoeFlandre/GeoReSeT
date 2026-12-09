"""Trackio logging of long jobs: off unless asked for, and never the reason a job fails."""

from __future__ import annotations

from typing import Any

import pytest

from georeset_common import tracking
from georeset_common.tracking import SPACE_VARIABLE, tracked, untracked

SPACE = "me/GeoReSeT-trackio"


class FakeTrackio:
    """Record the calls a job makes to Trackio; fail where asked."""

    def __init__(self, *, refuse: str = "") -> None:
        self.calls: list[tuple[str, Any]] = []
        self.refuse = refuse

    def _call(self, name: str, value: Any) -> None:
        self.calls.append((name, value))
        if name == self.refuse:
            raise ConnectionError(name)

    def init(self, **options: Any) -> None:
        self._call("init", options)

    def log(self, metrics: dict[str, float]) -> None:
        self._call("log", metrics)

    def finish(self) -> None:
        self._call("finish", None)


def test_without_a_space_nothing_is_logged() -> None:
    fake = FakeTrackio()

    with tracked("GeoReSeT-Corpus", "label", {"model": "lfm"}, environ={}, backend=fake) as log:
        log({"rows": 1.0})

    assert fake.calls == []


def test_a_run_logs_to_the_space_and_finishes() -> None:
    fake = FakeTrackio()

    with tracked(
        "GeoReSeT-Corpus", "label", {"model": "lfm"}, environ={SPACE_VARIABLE: SPACE}, backend=fake
    ) as log:
        log({"rows": 1.0})
        log({"rows": 2.0})

    assert fake.calls == [
        (
            "init",
            {"project": "GeoReSeT-Corpus", "name": "label", "space_id": SPACE, "config": {"model": "lfm"}},
        ),
        ("log", {"rows": 1.0}),
        ("log", {"rows": 2.0}),
        ("finish", None),
    ]


def test_a_failed_job_still_finishes_its_run() -> None:
    fake = FakeTrackio()

    with (
        pytest.raises(ValueError, match="job"),
        tracked("GeoReSeT-Corpus", "label", environ={SPACE_VARIABLE: SPACE}, backend=fake),
    ):
        raise ValueError("job")

    assert fake.calls[0] == (
        "init",
        {"project": "GeoReSeT-Corpus", "name": "label", "space_id": SPACE, "config": {}},
    )
    assert fake.calls[-1] == ("finish", None)


def test_trackio_that_cannot_start_leaves_the_job_untracked(capsys) -> None:
    fake = FakeTrackio(refuse="init")

    with tracked("GeoReSeT-Corpus", "label", environ={SPACE_VARIABLE: SPACE}, backend=fake) as log:
        log({"rows": 1.0})

    assert [name for name, _ in fake.calls] == ["init"]
    assert capsys.readouterr().err == "trackio: not tracking this run (ConnectionError: init)\n"


@pytest.mark.parametrize("step", ["log", "finish"])
def test_trackio_that_fails_later_never_fails_the_job(step: str, capsys) -> None:
    fake = FakeTrackio(refuse=step)

    with tracked("GeoReSeT-Corpus", "label", environ={SPACE_VARIABLE: SPACE}, backend=fake) as log:
        log({"rows": 1.0})
        log({"rows": 2.0})

    steps = [name for name, _ in fake.calls]
    assert steps == (["init", "log"] if step == "log" else ["init", "log", "log", "finish"])
    assert capsys.readouterr().err == f"trackio: {step} failed (ConnectionError: {step})\n"


def test_the_default_backend_is_trackio(monkeypatch) -> None:
    fake = FakeTrackio()
    monkeypatch.setitem(__import__("sys").modules, "trackio", fake)

    with tracked("GeoReSeT-Corpus", "label", environ={SPACE_VARIABLE: SPACE}):
        pass

    assert [name for name, _ in fake.calls] == ["init", "finish"]


def test_the_environment_is_read_by_default(monkeypatch) -> None:
    monkeypatch.delenv(SPACE_VARIABLE, raising=False)
    fake = FakeTrackio()

    with tracked("GeoReSeT-Corpus", "label", backend=fake) as log:
        log({"rows": 1.0})

    assert fake.calls == []
    assert tracking.SPACE_VARIABLE == "GEORESET_TRACKIO"


def test_untracked_logs_nothing() -> None:
    assert untracked({"rows": 1.0}) is None
