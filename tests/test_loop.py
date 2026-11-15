import json
from collections import Counter
from datetime import datetime

import pytest

from g5k_dispatch import loop
from g5k_dispatch.config import Config, Pool, WorkItem
from g5k_dispatch.oar import Job
from g5k_dispatch.policy import GpuPool, Limits, Pending, Placement

NIGHT = datetime(2026, 11, 15, 22, 0)
DAY = datetime(2026, 11, 16, 18, 30)
POOLS = (Pool("nancy", "gres", "L40S", 48), Pool("sophia", "esterel", "A40", 48, besteffort=True))
CONFIG = Config(
    "tr", "pending-cmd", "bash job.sh", "test -d src", POOLS, Limits(per_item=10, items_per_job=1)
)


def _job(**overrides):
    job = {
        "id": 1,
        "site": "nancy",
        "cluster": "gres",
        "key": "w",
        "submitted": 0.0,
        "state": "Running",
        "remaining_at_submit": 3,
        "queue": "default",
    }
    return {**job, **overrides}


def test_state_round_trips_and_defaults_when_missing(tmp_path):
    path = tmp_path / "d" / "state.json"
    assert loop.State.load(path) == loop.State()
    state = loop.State(jobs=[_job()], failures={"a/b": 1}, no_progress={"w": 2})
    state.save(path)
    assert loop.State.load(path) == state


def test_pending_runs_the_command_and_parses_its_items():
    assert loop.pending("""echo '[{"key": "w", "memory_gb": 16, "remaining": 2}]'""") == [
        WorkItem("w", 16, 2)
    ]


def test_pending_fails_when_the_command_fails():
    with pytest.raises(Exception):  # noqa: B017 (any subprocess failure)
        loop.pending("exit 3")


def test_refresh_drops_ended_jobs_and_counts_progress():
    state = loop.State(jobs=[_job(id=1), _job(id=2, key="v")], no_progress={"w": 2, "v": 1})
    stale = loop.refresh(state, {"nancy": []}, {"w": 2, "v": 3}, now=0.0)
    assert (stale, state.jobs) == ([], [])
    assert state.no_progress == {"w": 0, "v": 2}


def test_refresh_counts_a_missing_item_as_progress():
    state = loop.State(jobs=[_job()])
    loop.refresh(state, {}, {}, now=0.0)
    assert state.no_progress == {"w": 0}


def test_refresh_keeps_live_jobs_and_returns_stale_waiting_ones():
    active = {
        "nancy": [
            Job(1, "tr", "Running", False),
            Job(2, "tr", "Waiting", False),
            Job(3, "tr", "Waiting", False),
        ]
    }
    now = loop.STALE_WAIT_S + 10.0
    state = loop.State(jobs=[_job(id=1), _job(id=2, submitted=9.0), _job(id=3, submitted=10.0)])
    assert loop.refresh(state, active, {"w": 3}, now) == [("nancy", 2)]
    assert [(job["id"], job["state"]) for job in state.jobs] == [(1, "Running"), (3, "Waiting")]
    assert state.no_progress == {}


def test_orphans_are_untracked_waiting_jobs_of_this_dispatcher():
    active = {
        "nancy": [
            Job(1, "tr", "Waiting", False),
            Job(2, "tr", "Waiting", False),
            Job(3, "other", "Waiting", False),
            Job(4, "tr", "Running", False),
        ]
    }
    assert loop.orphans("tr", loop.State(jobs=[_job(id=1)]), active) == [("nancy", 2)]


def test_gpu_pools_subtract_waiting_jobs_skip_failed_clusters_and_keep_besteffort_by_day():
    free = {"nancy": Counter({"gres|L40S": 3}), "sophia": Counter({"esterel|A40": 2})}
    state = loop.State(jobs=[_job(state="Waiting"), _job(id=2), _job(id=3, cluster="x", state="Waiting")])
    assert loop.gpu_pools(CONFIG, state, free, daytime=False) == [
        GpuPool("nancy", "gres", 48, 2, True, False),
        GpuPool("sophia", "esterel", 48, 2, True, True),
    ]
    assert loop.gpu_pools(CONFIG, state, free, daytime=True) == [
        GpuPool("sophia", "esterel", 48, 2, True, True)
    ]
    failed = loop.State(failures={"nancy/gres": loop.MAX_FAILURES_PER_CLUSTER - 1, "sophia/esterel": 2})
    assert [p.site for p in loop.gpu_pools(CONFIG, failed, free, daytime=False)] == ["nancy"]
    assert loop.gpu_pools(CONFIG, loop.State(), {"sophia": Counter()}, daytime=False) == [
        GpuPool("sophia", "esterel", 48, 0, True, True)
    ]


def test_wanted_tops_items_up_to_their_target():
    items = [WorkItem("w", 16, 5, fp16_ok=True), WorkItem("done", 16, 0), WorkItem("full", 8, 2)]
    state = loop.State(jobs=[_job(key="w"), _job(id=2, key="full"), _job(id=3, key="full")])
    assert loop.wanted(CONFIG, items, state) == [Pending("w", 16, True, 4)]


def test_wanted_skips_running_exclusive_items_and_given_up_ones():
    items = [WorkItem("x", 8, 3, exclusive=True), WorkItem("y", 8, 2, exclusive=True), WorkItem("z", 8, 1)]
    state = loop.State(
        jobs=[_job(key="x")], no_progress={"z": loop.MAX_NO_PROGRESS, "y": loop.MAX_NO_PROGRESS - 1}
    )
    assert loop.wanted(CONFIG, items, state) == [Pending("y", 8, False, 2)]


def test_job_env_adds_the_placement_to_the_items_env():
    env = loop.job_env(
        WorkItem("w", 8, 1, env={"MODEL": "m"}), Placement("w", "nancy", "gres", "float16", "default", 1, 3)
    )
    assert env == {"MODEL": "m", "WORK_KEY": "w", "DTYPE": "float16", "SHARD_INDEX": "1", "SHARD_COUNT": "3"}


class FakeGrid(loop.Grid):
    def __init__(self, jobs=None, free=None, ids=None, ready=("nancy", "sophia")):
        self.submitted, self.cancelled = [], []
        self._ids = list(ids or [])
        super().__init__(
            jobs=lambda site: (jobs or {}).get(site, []),
            free=lambda site: (free or {}).get(site, Counter()),
            ready=lambda site, check: site in ready,
            submit=lambda site, line: (
                self.submitted.append((site, line)) or (self._ids.pop(0) if self._ids else None)
            ),
            cancel=lambda site, job_id: self.cancelled.append((site, job_id)),
            usage=lambda site: "ok",
        )


def test_launch_records_jobs_and_counts_refusals():
    grid = FakeGrid(ids=[11])
    state = loop.State()
    placements = [Placement("w", "nancy", "gres"), Placement("w", "sophia", "esterel", queue="besteffort")]
    loop.launch(CONFIG, grid, state, placements, [WorkItem("w", 8, 4)], now=5.0)
    assert state.jobs == [
        {
            "id": 11,
            "site": "nancy",
            "cluster": "gres",
            "key": "w",
            "submitted": 5.0,
            "state": "Waiting",
            "remaining_at_submit": 4,
            "queue": "default",
        }
    ]
    assert state.failures == {"sophia/esterel": 1}
    assert "WORK_KEY=w" in grid.submitted[0][1]
    assert "cluster='gres'" in grid.submitted[0][1]


def test_finished_once_every_item_is_done_or_given_up():
    state = loop.State(no_progress={"b": loop.MAX_NO_PROGRESS})
    assert loop.finished([WorkItem("a", 8, 0), WorkItem("b", 8, 3)], state)
    assert not loop.finished([WorkItem("a", 8, 1)], state)
    assert not loop.finished([WorkItem("b", 8, 3)], loop.State(no_progress={"b": loop.MAX_NO_PROGRESS - 1}))


def _dispatcher(tmp_path, monkeypatch, items, grid, dry_run=False):
    monkeypatch.setattr(loop, "pending", lambda command: items)
    return loop.Dispatcher(CONFIG, tmp_path / "state.json", grid, dry_run)


def test_a_night_cycle_places_jobs_on_free_gpus_and_saves_them(tmp_path, monkeypatch, capsys):
    grid = FakeGrid(
        jobs={"nancy": [Job(9, "other", "Running", False)], "sophia": []},
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 1})},
        ids=[21, 22, 23],
    )
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid)
    assert dispatcher.cycle(NIGHT) is False
    assert [site for site, _ in grid.submitted] == ["nancy", "nancy", "sophia"]
    saved = json.loads((tmp_path / "state.json").read_text())
    assert [job["id"] for job in saved["jobs"]] == [21, 22, 23]
    out = capsys.readouterr().out
    assert "22:00: remaining w 5; tracked jobs 0; new 3" in out
    assert "policy nancy: ok" in out


def test_caps_count_every_job_of_the_user(tmp_path, monkeypatch):
    config = Config(
        "tr", "p", "j", "r", POOLS, Limits(per_site=1, besteffort=1, per_item=10, items_per_job=1)
    )
    grid = FakeGrid(
        jobs={"nancy": [Job(9, "other", "Running", False)], "sophia": [Job(8, "x", "Running", True)]},
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 2})},
        ids=[1, 2],
    )
    monkeypatch.setattr(loop, "pending", lambda command: [WorkItem("w", 16, 5)])
    loop.Dispatcher(config, tmp_path / "s.json", grid).cycle(NIGHT)
    assert grid.submitted == []


def test_a_cycle_ignores_sites_that_are_not_ready_and_cancels_stale_and_orphan_jobs(tmp_path, monkeypatch):
    loop.State(jobs=[_job(id=1, state="Waiting")]).save(tmp_path / "state.json")
    grid = FakeGrid(
        jobs={"nancy": [Job(1, "tr", "Waiting", False), Job(2, "tr", "Waiting", False)]},
        free={"nancy": Counter({"gres|L40S": 1})},
        ready=("nancy",),
    )
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 0)], grid)
    assert dispatcher.cycle(NIGHT) is True
    assert grid.cancelled == [("nancy", 1), ("nancy", 2)]
    assert grid.submitted == []


def test_a_day_cycle_uses_only_besteffort_pools(tmp_path, monkeypatch):
    grid = FakeGrid(
        jobs={"nancy": [], "sophia": []},
        free={"nancy": Counter({"gres|L40S": 2}), "sophia": Counter({"esterel|A40": 1})},
        ids=[5],
    )
    _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid).cycle(DAY)
    assert [site for site, _ in grid.submitted] == ["sophia"]


def test_a_dry_run_submits_nothing(tmp_path, monkeypatch, capsys):
    grid = FakeGrid(jobs={"nancy": []}, free={"nancy": Counter({"gres|L40S": 2})}, ready=("nancy",))
    dispatcher = _dispatcher(tmp_path, monkeypatch, [WorkItem("w", 16, 5)], grid, dry_run=True)
    dispatcher.run(clock=lambda: NIGHT, sleep=lambda s: pytest.fail("a dry run does one cycle"))
    assert grid.submitted == []
    assert "new 2" in capsys.readouterr().out


def test_run_retries_failed_cycles_until_done(tmp_path, monkeypatch, capsys):
    outcomes = iter([RuntimeError("ssh down"), False, True])

    def cycle(self, now):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(loop.Dispatcher, "cycle", cycle)
    sleeps = []
    loop.Dispatcher(CONFIG, tmp_path / "s.json", FakeGrid()).run(clock=lambda: NIGHT, sleep=sleeps.append)
    assert sleeps == [loop.POLL_S, loop.POLL_S]
    assert "cycle failed, retrying in 300s: RuntimeError('ssh down')" in capsys.readouterr().out
