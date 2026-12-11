"""Decide what the controller does in one cycle, from what every site reports.

The controller keeps each site's queue a few items deep per running worker,
returns the claims of dead jobs to the queue, pulls items back from sites with
no running worker, and keeps at most two waiting worker jobs per GPU cluster.
It submits no more workers than the remaining items need, and blocks a cluster
for two hours after two failed workers in a row. Every function here is pure;
the ssh and OAR calls live in ``g5k``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import chain, islice, zip_longest
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

WORKER_PREFIX = "gr-w-"
RUNNING_STATES = frozenset({"Running", "Launching", "toLaunch", "Finishing"})
DEPTH_PER_WORKER = 12
ITEMS_PER_WORKER = 4
MAX_WAITING_PER_CLUSTER = 2
MAX_JOBS = 60
STRIKES = 2
BLOCK = timedelta(hours=2)
RATE_WINDOW = timedelta(hours=1)
HISTORY = timedelta(hours=3)


@dataclass(frozen=True)
class Job:
    """One worker job of the account."""

    job_id: int
    cluster: str
    state: str

    @property
    def running(self) -> bool:
        """Return True when the job holds its GPU."""
        return self.state in RUNNING_STATES


@dataclass(frozen=True)
class SiteView:
    """What one site reports: its queue, claims, outbox and worker jobs."""

    queue: frozenset[int]
    claimed: Mapping[str, frozenset[int]]
    outbox: frozenset[int]
    jobs: tuple[Job, ...]

    def running_ids(self) -> set[str]:
        """Return the ids of the running worker jobs, as claim folder names."""
        return {str(job.job_id) for job in self.jobs if job.running}

    def running_count(self) -> int:
        """Return the number of running worker jobs."""
        return len(self.running_ids())


@dataclass
class JobMemory:
    """What the controller saw of one worker job while it lived."""

    site: str
    cluster: str
    ran: bool = False
    saw_queue: bool = False
    claimed: set[int] = field(default_factory=set)


@dataclass
class Memory:
    """Controller state kept between cycles."""

    jobs: dict[int, JobMemory] = field(default_factory=dict)
    strikes: dict[str, int] = field(default_factory=dict)
    blocked: dict[str, str] = field(default_factory=dict)
    history: list[tuple[str, int]] = field(default_factory=list)


@dataclass(frozen=True)
class Actions:
    """Everything to do on the sites in one cycle."""

    release: dict[str, list[str]]
    dequeue: dict[str, list[int]]
    enqueue: dict[str, list[int]]
    submit: dict[str, list[str]]
    cancel: dict[str, list[int]]


def worker_name(cluster: str, root: str) -> str:
    """Return the job name of a worker: its cluster and its run's root.

    The root keeps the controllers of runs that share the queue apart: each one
    sees, feeds and cancels only its own workers.
    """
    return f"{WORKER_PREFIX}{cluster}.{root}"


def parse_jobs(oarstat: Mapping[str, object], root: str) -> tuple[Job, ...]:
    """Read the root's worker jobs out of ``oarstat -u -J``; others are ignored."""
    found = (_worker(key, value, root) for key, value in oarstat.items())
    jobs = [job for job in found if job is not None]
    return tuple(sorted(jobs, key=lambda job: job.job_id))


def _worker(key: str, value: object, root: str) -> Job | None:
    record = value if isinstance(value, dict) else {}
    name = str(record.get("name") or "")
    cluster = name.removeprefix(WORKER_PREFIX).removesuffix(f".{root}")
    if name != worker_name(cluster, root):
        return None
    state = str(record.get("state") or "")
    return Job(int(key), cluster, state)


def complete_items(done: Iterable[int], sites: Mapping[str, SiteView]) -> set[int]:
    """Return the items with results, collected or still in a site outbox."""
    complete = set(done)
    for view in sites.values():
        complete |= view.outbox
    return complete


def plan(
    total: int,
    complete: set[int],
    sites: Mapping[str, SiteView],
    clusters: Mapping[str, tuple[str, ...]],
    blocked: Iterable[str],
) -> Actions:
    """Decide the queue moves, submissions and cancels of one cycle."""
    release = {site: _dead_claims(view) for site, view in sites.items()}
    queues = {site: _queue_after_release(view) for site, view in sites.items()}
    dequeue = {site: _to_dequeue(queues[site], complete, view) for site, view in sites.items()}
    kept = {site: queues[site] - set(dequeue[site]) for site in sites}
    pending = _pending(total, complete, kept, sites)
    enqueue = _fill(pending, kept, sites)
    remaining = total - len(complete)
    want = min(MAX_JOBS, math.ceil(remaining / ITEMS_PER_WORKER))
    submit = _submissions(sites, clusters, set(blocked), want)
    cancel = _cancels(sites, want)
    return Actions(release, dequeue, enqueue, submit, cancel)


def _dead_claims(view: SiteView) -> list[str]:
    alive = view.running_ids()
    return sorted(job for job in view.claimed if job not in alive)


def _queue_after_release(view: SiteView) -> set[int]:
    queue = set(view.queue)
    for job in _dead_claims(view):
        queue |= view.claimed[job]
    return queue


def _to_dequeue(queue: set[int], complete: set[int], view: SiteView) -> list[int]:
    if view.running_count() == 0:
        return sorted(queue)
    return sorted(queue & complete)


def _pending(
    total: int,
    complete: set[int],
    kept: Mapping[str, set[int]],
    sites: Mapping[str, SiteView],
) -> list[int]:
    busy: set[int] = set()
    for site, view in sites.items():
        busy |= kept[site]
        for job in view.running_ids():
            busy |= view.claimed.get(job, frozenset())
    taken = complete | busy
    return [index for index in range(total) if index not in taken]


def _fill(
    pending: list[int],
    kept: Mapping[str, set[int]],
    sites: Mapping[str, SiteView],
) -> dict[str, list[int]]:
    enqueue: dict[str, list[int]] = {site: [] for site in sites}
    available = iter(pending)
    for site, view in sites.items():
        deficit = DEPTH_PER_WORKER * view.running_count() - len(kept[site])
        enqueue[site] = list(islice(available, max(0, deficit)))
    return enqueue


def _active(sites: Mapping[str, SiteView]) -> int:
    return sum(len(view.jobs) for view in sites.values())


def _waiting(view: SiteView, cluster: str) -> int:
    return sum(1 for job in view.jobs if job.cluster == cluster and not job.running)


def _submissions(
    sites: Mapping[str, SiteView],
    clusters: Mapping[str, tuple[str, ...]],
    blocked: set[str],
    want: int,
) -> dict[str, list[str]]:
    submit: dict[str, list[str]] = {site: [] for site in sites}
    room = want - _active(sites)
    for site, cluster in _interleave(clusters, set(sites)):
        if room <= 0:
            break
        if _has_room(sites[site], cluster, blocked):
            submit[site].append(cluster)
            room -= 1
    return submit


def _has_room(view: SiteView, cluster: str, blocked: set[str]) -> bool:
    return cluster not in blocked and _waiting(view, cluster) < MAX_WAITING_PER_CLUSTER


def _interleave(clusters: Mapping[str, tuple[str, ...]], reachable: set[str]) -> list[tuple[str, str]]:
    """Order (site, cluster) pairs round-robin over the reachable sites."""
    lists = [_pairs(site, clusters[site]) for site in clusters if site in reachable]
    return list(filter(None, chain.from_iterable(zip_longest(*lists))))


def _pairs(site: str, names: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(site, name) for name in names]


def _cancels(sites: Mapping[str, SiteView], want: int) -> dict[str, list[int]]:
    excess = _active(sites) - want
    waiting = sorted(_waiting_jobs(sites), reverse=True)
    cancel: dict[str, list[int]] = {site: [] for site in sites}
    for job_id, site in waiting[: max(0, excess)]:
        cancel[site].append(job_id)
    return cancel


def _waiting_jobs(sites: Mapping[str, SiteView]) -> list[tuple[int, str]]:
    return [(job.job_id, site) for site, view in sites.items() for job in view.jobs if not job.running]


def observe(
    memory: Memory,
    sites: Mapping[str, SiteView],
    complete: set[int],
    now: datetime,
) -> None:
    """Record what each worker job did, and score the jobs that ended."""
    listed: set[int] = set()
    for site, view in sites.items():
        for job in view.jobs:
            listed.add(job.job_id)
            _remember(memory, site, view, job)
    for job_id in sorted(set(memory.jobs) - listed):
        ended = memory.jobs.pop(job_id)
        _score_ended(memory, ended, complete, now)
    _expire_blocks(memory, now)
    _record_progress(memory, len(complete), now)


def _remember(memory: Memory, site: str, view: SiteView, job: Job) -> None:
    seen = memory.jobs.setdefault(job.job_id, JobMemory(site, job.cluster))
    if job.running:
        seen.ran = True
        seen.saw_queue = seen.saw_queue or bool(view.queue)
        seen.claimed |= view.claimed.get(str(job.job_id), frozenset())


def _score_ended(memory: Memory, ended: JobMemory, complete: set[int], now: datetime) -> None:
    if not ended.ran:
        return
    if ended.claimed & complete:
        memory.strikes[ended.cluster] = 0
    elif ended.claimed or ended.saw_queue:
        record_failure(memory, ended.cluster, now)


def record_failure(memory: Memory, cluster: str, now: datetime) -> None:
    """Count one failure on a cluster; block it after too many in a row."""
    memory.strikes[cluster] = memory.strikes.get(cluster, 0) + 1
    if memory.strikes[cluster] >= STRIKES:
        memory.blocked[cluster] = (now + BLOCK).isoformat()
        memory.strikes[cluster] = 0


def _expire_blocks(memory: Memory, now: datetime) -> None:
    memory.blocked = {
        cluster: until for cluster, until in memory.blocked.items() if datetime.fromisoformat(until) > now
    }


def _record_progress(memory: Memory, complete: int, now: datetime) -> None:
    memory.history.append((now.isoformat(), complete))
    oldest = now - HISTORY
    memory.history = [sample for sample in memory.history if datetime.fromisoformat(sample[0]) >= oldest]


def rate_per_hour(memory: Memory, now: datetime) -> float:
    """Return items completed per hour over the last hour of history."""
    window = [sample for sample in memory.history if datetime.fromisoformat(sample[0]) >= now - RATE_WINDOW]
    if len(window) < 2:  # noqa: PLR2004
        return 0.0
    (start, first), (end, last) = window[0], window[-1]
    began: datetime = datetime.fromisoformat(start)
    ended: datetime = datetime.fromisoformat(end)
    hours = (ended - began).total_seconds() / 3600
    return (last - first) / hours if hours > 0 else 0.0


def dump_memory(memory: Memory) -> str:
    """Serialise the controller memory."""
    jobs = {
        str(job_id): {
            "site": seen.site,
            "cluster": seen.cluster,
            "ran": seen.ran,
            "saw_queue": seen.saw_queue,
            "claimed": sorted(seen.claimed),
        }
        for job_id, seen in memory.jobs.items()
    }
    payload = {
        "jobs": jobs,
        "strikes": memory.strikes,
        "blocked": memory.blocked,
        "history": memory.history,
    }
    return json.dumps(payload, sort_keys=True)


def load_memory(text: str) -> Memory:
    """Read the controller memory; an empty text starts fresh."""
    if not text.strip():
        return Memory()
    payload = json.loads(text)
    jobs = {
        int(job_id): JobMemory(
            site=seen["site"],
            cluster=seen["cluster"],
            ran=seen["ran"],
            saw_queue=seen["saw_queue"],
            claimed=set(seen["claimed"]),
        )
        for job_id, seen in payload["jobs"].items()
    }
    history = [(str(when), int(count)) for when, count in payload["history"]]
    return Memory(jobs, dict(payload["strikes"]), dict(payload["blocked"]), history)
