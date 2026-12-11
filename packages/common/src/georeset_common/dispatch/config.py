"""Dispatcher configuration (TOML) and the work items a project's ``pending`` command reports (JSON)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from georeset_common.dispatch.policy import JOB_MINUTES, Limits

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class Pool:
    """A GPU cluster the user may submit to; ``besteffort`` pools are used only through that queue."""

    site: str
    cluster: str
    gpu_model: str
    memory_gb: int
    bf16: bool = True
    besteffort: bool = False


@dataclass(frozen=True)
class Config:
    """A project's dispatcher settings, read from a TOML file.

    ``name`` names the OAR jobs; ``pending`` prints the work items as JSON; ``job`` runs on a GPU node;
    ``ready`` is a shell test that passes on a site's frontend once the site can run ``job``.
    """

    name: str
    pending: str
    job: str
    ready: str
    pools: tuple[Pool, ...]
    limits: Limits = field(default_factory=Limits)
    minutes: int = JOB_MINUTES

    @property
    def sites(self) -> list[str]:
        """The sites of the pools, each once, sorted."""
        return sorted({pool.site for pool in self.pools})


@dataclass(frozen=True)
class WorkItem:
    """Pending work of one kind, as the project's ``pending`` command reports it.

    ``exclusive``: start a new batch only once none of its jobs runs (each job
    of a batch then takes its own ``SHARD_INDEX`` of ``SHARD_COUNT``). ``env`` is passed to its jobs.
    ``done``, when given, counts the units finished so far: a job made progress when it grew. Without it,
    when ``remaining`` shrank (wrong while work is still being added).
    """

    key: str
    memory_gb: int
    remaining: int
    fp16_ok: bool = False
    exclusive: bool = False
    env: dict[str, str] = field(default_factory=dict)
    done: int | None = None

    @property
    def progress(self) -> int:
        """A count that decreases as the work progresses."""
        return self.remaining if self.done is None else -self.done


def _pool(entry: dict[str, Any]) -> Pool:
    return Pool(
        entry["site"],
        entry["cluster"],
        entry["gpu_model"],
        int(entry["memory_gb"]),
        bool(entry.get("bf16", True)),
        entry.get("queue") == "besteffort",
    )


def load(path: Path) -> Config:
    """Read a dispatcher configuration from a TOML file."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Config(
        name=raw["name"],
        pending=raw["pending"],
        job=raw["job"],
        ready=raw["ready"],
        pools=tuple(_pool(entry) for entry in raw["sites"]),
        limits=Limits(**raw.get("limits", {})),
        minutes=int(raw.get("minutes", JOB_MINUTES)),
    )


def work_items(text: str) -> list[WorkItem]:
    """Work items from the ``pending`` command's JSON output (a list of objects), in priority order."""
    return [WorkItem(**item) for item in json.loads(text)]
