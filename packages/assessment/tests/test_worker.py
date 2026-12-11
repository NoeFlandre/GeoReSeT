from pathlib import Path

import polars as pl

from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.worker import (
    Limits,
    WorkerJob,
    claim_count,
    item_rows,
    work,
)
from georeset_corpus_assessment.workqueue import enqueue, snapshot
from support import CONFIG, FakeEngine, make_order


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_job(tmp_path: Path, legend: Legend, engine: FakeEngine) -> WorkerJob:
    return WorkerJob(make_order(10), legend, engine, tmp_path, "7", CONFIG, item_size=4)


def test_claim_count_covers_twice_the_engine_batch() -> None:
    assert claim_count(256, 250) == 3
    assert claim_count(1, 250) == 1


def test_item_rows_are_a_block_of_positions() -> None:
    assert item_rows(make_order(10), 2, 4)["position"].to_list() == [8, 9]


def test_worker_answers_every_item_then_leaves_when_idle(tmp_path: Path, legend: Legend) -> None:
    enqueue(tmp_path, [0, 1, 2])
    engine = FakeEngine()
    clock = Clock()
    limits = Limits(deadline=1e9, idle_seconds=30, claim_count=2, poll_seconds=20)
    finished = work(make_job(tmp_path, legend, engine), limits, clock, clock.sleep, lambda: "t")
    assert finished == [0, 1, 2]
    assert engine.calls == 2
    assert snapshot(tmp_path).outbox == frozenset({0, 1, 2})
    rows = pl.read_parquet(tmp_path / "outbox" / "item-00002.parquet")
    assert rows["position"].to_list() == [8, 9]
    assert not (tmp_path / "claimed" / "7").exists()
    assert clock.now == 40


def test_worker_stops_at_the_deadline_and_gives_claims_back(tmp_path: Path, legend: Legend) -> None:
    enqueue(tmp_path, [0])
    clock = Clock()
    clock.now = 5.0
    limits = Limits(deadline=5.0, idle_seconds=30, claim_count=1)
    job = make_job(tmp_path, legend, FakeEngine())
    assert work(job, limits, clock, clock.sleep, lambda: "t") == []
    assert snapshot(tmp_path).queue == frozenset({0})
