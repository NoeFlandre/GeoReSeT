from datetime import UTC, datetime

import pytest

from georeset_common.dispatch.policy import (
    PARIS,
    GpuPool,
    Limits,
    Pending,
    choose_placements,
    crosses_boundary,
    jobs_for,
    paris_now,
)

LIMITS = Limits()


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (datetime(2026, 11, 13, 11, 30, tzinfo=PARIS), False),
        (datetime(2026, 11, 13, 18, 30, tzinfo=PARIS), True),
        (datetime(2026, 11, 13, 8, 30, tzinfo=PARIS), True),
        (datetime(2026, 11, 13, 9, 0, tzinfo=PARIS), False),
        (datetime(2026, 11, 13, 18, 0, tzinfo=PARIS), False),
        (datetime(2026, 11, 13, 19, 30, tzinfo=PARIS), False),
        (datetime(2026, 11, 13, 23, 30, tzinfo=PARIS), False),
    ],
)
def test_crosses_boundary(start, expected):
    assert crosses_boundary(start) is expected


@pytest.mark.parametrize(
    "start",
    [datetime(2026, 11, 13, 8, 0, 30, tzinfo=PARIS), datetime(2026, 11, 13, 8, 0, 0, 500, tzinfo=PARIS)],
)
def test_a_job_starting_within_the_minute_before_the_hour_crosses_it(start):
    assert crosses_boundary(start)


def test_crosses_boundary_keeps_the_time_zone():
    assert crosses_boundary(datetime(2026, 11, 13, 8, 30, tzinfo=UTC))
    assert not crosses_boundary(datetime(2026, 11, 13, 11, 30, tzinfo=UTC))


def test_a_long_job_crosses_the_next_mornings_boundary():
    assert crosses_boundary(datetime(2026, 11, 13, 23, 30, tzinfo=PARIS), minutes=10 * 60)


def _pool(site, cluster, memory, free, *, bf16=True, besteffort=False):
    return GpuPool(site, cluster, memory, free, bf16=bf16, besteffort=besteffort)


def _place(pending, pools, per_site=None, besteffort=0, limits=LIMITS):
    return choose_placements(
        pending, pools, limits=limits, running_per_site=per_site or {}, running_besteffort=besteffort
    )


def test_big_work_only_goes_to_a_gpu_large_enough():
    pools = [_pool("nancy", "gres", 48, 5), _pool("nancy", "granite", 96, 1)]
    placements = _place([Pending("big", 80)], pools)
    assert [(p.key, p.cluster) for p in placements] == [("big", "granite")]


def test_memory_equal_to_the_need_fits():
    assert _place([Pending("w", 48)], [_pool("nancy", "gres", 48, 1)])[0].cluster == "gres"


def test_best_fit_keeps_large_gpus_for_large_work():
    pools = [_pool("nancy", "granite", 96, 1), _pool("nancy", "gres", 48, 1)]
    assert _place([Pending("small", 16)], pools)[0].cluster == "gres"


def test_ties_are_broken_by_site_then_cluster():
    pools = [_pool("sophia", "b", 48, 1), _pool("nancy", "b", 48, 1), _pool("nancy", "a", 48, 1)]
    assert [(p.site, p.cluster) for p in _place([Pending("w", 8, jobs=3)], pools)] == [
        ("nancy", "a"),
        ("nancy", "b"),
        ("sophia", "b"),
    ]


def test_per_site_cap_applies_and_counts_running_jobs():
    pools = [_pool("nancy", "gres", 48, 30), _pool("sophia", "musa", 96, 30)]
    placements = _place([Pending("w", 8, jobs=60)], pools, per_site={"nancy": 20})
    assert sum(p.site == "nancy" for p in placements) == LIMITS.per_site - 20
    assert sum(p.site == "sophia" for p in placements) == LIMITS.per_site


def test_total_cap_counts_running_jobs_and_stops_mid_batch():
    pools = [_pool("nancy", "gres", 96, 30)]
    placements = _place([Pending("w", 24, jobs=10)], pools, per_site={"sophia": 55})
    assert len(placements) == LIMITS.total - 55


def test_no_free_gpu_no_placement():
    assert _place([Pending("a", 8)], [_pool("nancy", "gres", 48, 0)]) == []


def test_free_gpus_are_used_up_one_per_job():
    assert len(_place([Pending("w", 8, jobs=5)], [_pool("nancy", "gres", 96, 2)])) == 2


def test_default_queue_is_preferred_over_besteffort():
    pools = [_pool("sophia", "esterel45", 96, 5, besteffort=True), _pool("nancy", "gres", 48, 5)]
    placement = _place([Pending("big", 40)], pools)[0]
    assert (placement.cluster, placement.queue) == ("gres", "default")


def test_besteffort_used_when_default_is_full():
    pools = [_pool("sophia", "esterel45", 96, 5, besteffort=True)]
    assert _place([Pending("big", 40)], pools)[0].queue == "besteffort"


def test_turing_pool_takes_only_fp16_work():
    pools = [_pool("nancy", "grue", 16, 5, bf16=False)]
    assert _place([Pending("bf16-only", 8, fp16_ok=False)], pools) == []
    assert _place([Pending("small", 8, fp16_ok=True)], pools)[0].dtype == "float16"


def test_bf16_pools_preferred_over_turing():
    pools = [_pool("nancy", "grue", 16, 5, bf16=False), _pool("nancy", "gres", 48, 5)]
    placement = _place([Pending("small", 8, fp16_ok=True)], pools)[0]
    assert (placement.cluster, placement.dtype) == ("gres", "bfloat16")


def test_besteffort_is_capped_and_counts_running_besteffort_jobs():
    pools = [_pool("sophia", "esterel36", 40, 20, besteffort=True)]
    assert len(_place([Pending("w", 8, jobs=10)], pools)) == LIMITS.besteffort
    assert len(_place([Pending("w", 8, jobs=10)], pools, besteffort=1)) == LIMITS.besteffort - 1


def test_items_are_placed_in_order_with_shard_indexes():
    pools = [_pool("nancy", "gres", 96, 4)]
    placements = _place([Pending("a", 24, jobs=3), Pending("b", 24, jobs=3)], pools)
    assert [(p.key, p.shard_index, p.shard_count) for p in placements] == [
        ("a", 0, 3),
        ("a", 1, 3),
        ("a", 2, 3),
        ("b", 0, 3),
    ]


def test_jobs_for_scales_with_remaining_units():
    limits = Limits(per_item=6, items_per_job=4)
    assert jobs_for(0, limits) == 1
    assert jobs_for(1, limits) == 1
    assert jobs_for(4, limits) == 1
    assert jobs_for(5, limits) == 2
    assert jobs_for(22, limits) == 6


def test_a_site_with_no_running_job_starts_from_zero():
    limits = Limits(per_site=1)
    assert len(_place([Pending("w", 8, jobs=3)], [_pool("nancy", "gres", 48, 5)], limits=limits)) == 1


def test_running_besteffort_defaults_to_none():
    pools = [_pool("sophia", "esterel", 48, 5, besteffort=True)]
    placements = choose_placements(
        [Pending("w", 8, jobs=3)], pools, limits=Limits(besteffort=1), running_per_site={}
    )
    assert len(placements) == 1


def test_the_clock_is_paris_time():
    assert paris_now().tzinfo is PARIS
