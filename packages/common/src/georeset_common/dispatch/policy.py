"""Placement policy for short Grid'5000 jobs. Pure: the I/O loop is ``georeset_common.dispatch.loop``.

Rules followed (Grid'5000 usage policy):
- A job of one hour or less is exempt from the daytime quota when submitted less than 10 minutes
  before it starts. Every job is one hour and is submitted only when its GPU is already free.
- Default queue: a job cannot cross 09:00 or 19:00 Paris time, checked every day (stricter than the
  weekend rule).
  Observed: a default-queue job submitted at 08:27 on a Saturday was scheduled to start at 09:03.
- Jobs are spread over sites and capped per site, in total and in the besteffort queue. The caps count
  every job of the user, whichever dispatcher submitted it.

Turing GPUs have no bf16: they take only work marked fp16_ok, and run it in float16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

PARIS = ZoneInfo("Europe/Paris")  # the usage policy's clock
JOB_MINUTES = 60
BOUNDARY_HOURS = (9, 19)


@dataclass(frozen=True)
class Limits:
    """Caps on the user's jobs: per site, in total, in besteffort, per work item; units per job."""

    per_site: int = 24
    total: int = 60
    besteffort: int = 4
    per_item: int = 6
    items_per_job: int = 4


@dataclass(frozen=True)
class GpuPool:
    """Free GPUs of one cluster, with their memory and dtype."""

    site: str
    cluster: str
    memory_gb: int
    free: int
    bf16: bool = True
    besteffort: bool = False


@dataclass(frozen=True)
class Pending:
    """New jobs wanted for one work item."""

    key: str
    memory_gb: int
    fp16_ok: bool = False
    jobs: int = 1


@dataclass(frozen=True)
class Placement:
    """One job to submit: its work item, cluster, dtype, queue and shard."""

    key: str
    site: str
    cluster: str
    dtype: str = "bfloat16"
    queue: str = "default"
    shard_index: int = 0
    shard_count: int = 1


def jobs_for(remaining: int, limits: Limits) -> int:
    """Parallel jobs for one work item: one per ``items_per_job`` remaining units, at most ``per_item``."""
    return max(1, min(limits.per_item, math.ceil(remaining / limits.items_per_job)))


def paris_now() -> datetime:
    """The current time in Paris, the clock of the 09:00 and 19:00 boundaries."""
    return datetime.now(PARIS)


def crosses_boundary(start: datetime, minutes: int = JOB_MINUTES) -> bool:
    """True when a job starting at ``start`` would straddle a 09:00 or 19:00 boundary."""
    end = start + timedelta(minutes=minutes)
    day = datetime.combine(start.date(), time(), start.tzinfo)
    while day <= end:  # pragma: no mutate (day == end is a midnight, before any boundary)
        for hour in BOUNDARY_HOURS:
            boundary = day.replace(hour=hour)
            if start < boundary < end:
                return True
        day += timedelta(days=1)
    return False


@dataclass
class _Budget:
    """Running counts for one ``choose_placements`` call: free GPUs, jobs per site and in total."""

    limits: Limits
    free: dict[tuple[str, str], int]
    per_site: dict[str, int]
    total: int
    besteffort_total: int

    def has_room(self, pool: GpuPool) -> bool:
        """True when ``pool`` has a free GPU and neither its site nor the besteffort cap is full."""
        return (
            self.free[(pool.site, pool.cluster)] > 0
            and self.per_site.get(pool.site, 0) < self.limits.per_site
            and (not pool.besteffort or self.besteffort_total < self.limits.besteffort)
        )

    def full(self) -> bool:
        """True when the total cap is reached."""
        return self.total >= self.limits.total

    def take(self, pool: GpuPool) -> None:
        """Count one more job on ``pool``."""
        self.free[(pool.site, pool.cluster)] -= 1
        self.per_site[pool.site] = self.per_site.get(pool.site, 0) + 1
        self.total += 1
        self.besteffort_total += pool.besteffort


def _fits(pool: GpuPool, item: Pending) -> bool:
    """True when the work fits in the GPU memory and the GPU's dtype suits it."""
    return pool.memory_gb >= item.memory_gb and (pool.bf16 or item.fp16_ok)


def _preference(pool: GpuPool) -> tuple[bool, bool, int, str, str]:
    """Sort key, smallest first: default queue, then bf16, then the smallest GPU so large ones stay free."""
    return (pool.besteffort, not pool.bf16, pool.memory_gb, pool.site, pool.cluster)


def _eligible(item: Pending, pools: Sequence[GpuPool], budget: _Budget) -> list[GpuPool]:
    """Pools that fit the work and still have room for one more job."""
    return [pool for pool in pools if _fits(pool, item) and budget.has_room(pool)]


def _placement(item: Pending, pool: GpuPool, slot: int) -> Placement:
    return Placement(
        item.key,
        pool.site,
        pool.cluster,
        "bfloat16" if pool.bf16 else "float16",
        "besteffort" if pool.besteffort else "default",
        slot,
        item.jobs,
    )


def _place_batch(item: Pending, pools: Sequence[GpuPool], budget: _Budget) -> list[Placement]:
    """Place up to ``item.jobs`` jobs for one item, one per slot, until a cap or the pools stop it."""
    placements: list[Placement] = []
    for slot in range(item.jobs):
        options = [] if budget.full() else _eligible(item, pools, budget)
        if not options:
            break
        best = min(options, key=_preference)
        placements.append(_placement(item, best, slot))
        budget.take(best)
    return placements


def choose_placements(
    pending: Sequence[Pending],
    pools: Sequence[GpuPool],
    *,
    limits: Limits,
    running_per_site: Mapping[str, int],
    running_besteffort: int = 0,
) -> list[Placement]:
    """Assign pending work, in priority order, to free GPUs.

    Each item gets up to ``Pending.jobs`` new jobs, one per free GPU, each with its own shard index.
    bf16 GPUs are preferred, then the smallest GPU that fits, so large GPUs stay free. Turing GPUs only
    take fp16-tolerant work.
    """
    budget = _Budget(
        limits=limits,
        free={(pool.site, pool.cluster): pool.free for pool in pools},
        per_site=dict(running_per_site),
        total=sum(running_per_site.values()),
        besteffort_total=running_besteffort,
    )
    placements: list[Placement] = []
    for item in pending:
        placements.extend(_place_batch(item, pools, budget))
    return placements
