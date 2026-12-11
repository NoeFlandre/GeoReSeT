"""One controller cycle: look at every site, collect results, act, report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from georeset_corpus_assessment.controller import (
    complete_items,
    observe,
    plan,
    rate_per_hour,
    record_failure,
)
from georeset_corpus_assessment.g5k import CommandError, apply_items
from georeset_corpus_assessment.workqueue import item_index

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import datetime
    from pathlib import Path

    from georeset_corpus_assessment.controller import Actions, Memory, SiteView
    from georeset_corpus_assessment.g5k import Grid


@dataclass(frozen=True)
class Setup:
    """The size of the run, where results go, and the GPU clusters per site."""

    items: int
    item_size: int
    results: Path
    clusters: Mapping[str, tuple[str, ...]]


def collected(results: Path) -> set[int]:
    """Return the items whose results are in the central folder."""
    if not results.is_dir():
        return set()
    found = (item_index(path.name) for path in results.iterdir())
    return {index for index in found if index is not None}


def look(grid: Grid, sites: list[str]) -> tuple[dict[str, SiteView], list[str]]:
    """Return what each reachable site reports, and the unreachable sites."""
    views: dict[str, SiteView] = {}
    unreachable: list[str] = []
    for site in sites:
        try:
            views[site] = grid.view(site)
        except (CommandError, ValueError, KeyError):
            unreachable.append(site)
    return views, unreachable


def act(grid: Grid, actions: Actions, memory: Memory, now: datetime) -> None:
    """Apply one cycle's decisions, site by site; a refused job counts as a failure."""
    for site in actions.release:
        _act_on_queue(grid, actions, site)
        if actions.cancel[site]:
            grid.cancel(site, actions.cancel[site])
        for cluster in actions.submit[site]:
            if not grid.submit(site, cluster):
                record_failure(memory, cluster, now)


def _act_on_queue(grid: Grid, actions: Actions, site: str) -> None:
    if actions.release[site]:
        grid.siteops(site, "release", ",".join(actions.release[site]))
    apply_items(grid, site, "dequeue", actions.dequeue[site])
    apply_items(grid, site, "enqueue", actions.enqueue[site])


def cycle(grid: Grid, setup: Setup, memory: Memory, now: datetime) -> dict[str, object]:
    """Run one cycle and return the status to publish."""
    views, unreachable = look(grid, list(setup.clusters))
    for site in list(views):
        try:
            grid.collect(site, setup.results)
        except CommandError:
            unreachable.append(site)
    done = collected(setup.results)
    complete = complete_items(done, views)
    observe(memory, views, complete, now)
    if len(done) < setup.items:
        reachable = {site: setup.clusters[site] for site in views}
        act(
            grid,
            plan(setup.items, complete, views, reachable, memory.blocked),
            memory,
            now,
        )
    return status(setup, views, memory, done=done, unreachable=unreachable, now=now)


def status(
    setup: Setup,
    views: Mapping[str, SiteView],
    memory: Memory,
    *,
    done: set[int],
    unreachable: list[str],
    now: datetime,
) -> dict[str, object]:
    """Return the progress report the status renderer shows."""
    rate = rate_per_hour(memory, now) * setup.item_size
    left = (setup.items - len(done)) * setup.item_size
    return {
        "updated": now.isoformat(timespec="seconds"),
        "done": len(done) * setup.item_size,
        "total": setup.items * setup.item_size,
        "rate_per_hour": round(rate),
        "eta_hours": round(left / rate, 2) if rate > 0 else None,
        "finished": len(done) >= setup.items,
        "sites": {site: _site_status(view) for site, view in views.items()},
        "clusters": _cluster_status(views),
        "blocked": sorted(memory.blocked),
        "unreachable": unreachable,
    }


def progress(report: Mapping[str, Any]) -> dict[str, float]:
    """Return the numbers of a progress report, as the controller logs them to Trackio each cycle."""
    sites = report["sites"].values()
    numbers = {
        "sentences_done": report["done"],
        "sentences_per_hour": report["rate_per_hour"],
        "eta_hours": report["eta_hours"],
        "running_workers": sum(site["running"] for site in sites),
        "waiting_workers": sum(site["waiting"] for site in sites),
    }
    return {name: float(value) for name, value in numbers.items() if value is not None}


def _site_status(view: SiteView) -> dict[str, int]:
    running = view.running_count()
    return {
        "running": running,
        "waiting": len(view.jobs) - running,
        "queue": len(view.queue),
        "claimed": sum(len(items) for items in view.claimed.values()),
    }


def _cluster_status(views: Mapping[str, SiteView]) -> dict[str, list[int]]:
    clusters: dict[str, list[int]] = {}
    for view in views.values():
        for job in view.jobs:
            counts = clusters.setdefault(job.cluster, [0, 0])
            counts[0 if job.running else 1] += 1
    return dict(sorted(clusters.items()))
