"""Log the progress and metrics of a long job to Trackio, when the job asks for it.

A job opts in by naming a Trackio Space in ``GEORESET_TRACKIO``, as the Grid'5000 job scripts do; tests,
local runs and command-line tools leave it unset, so they log nothing and need no token or network. The
GeoReSeT jobs share one Space, ``NoeFlandre/GeoReSeT-trackio``, with one Trackio project per repository.

Tracking never changes what a job writes and never fails it: if Trackio cannot start, the run goes
untracked; if a later call fails, logging stops. Each case is one line on standard error. Log once per
batch or shard, not per row: Trackio sends what it is given.

Usage, with the job's loop taking ``log`` and defaulting to ``untracked``, so its tests need no Trackio::

    def label(batches, log: Log = untracked) -> None:
        for batch in batches:
            ...
            log({"rows": done, "rows_per_s": rate})

    with tracked("GeoReSeT-Corpus", "label lfm25 shard 12", {"model": model}) as log:
        label(batches, log)
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol, TypeAlias, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

SPACE_VARIABLE = "GEORESET_TRACKIO"

Log: TypeAlias = "Callable[[Mapping[str, float]], None]"


class Backend(Protocol):  # pragma: no mutate block (signatures only)
    """What a job needs of Trackio: the ``trackio`` module itself, or a fake in tests."""

    def init(self, **options: object) -> object:
        """Start a run: ``project``, ``name``, ``space_id`` and ``config``."""
        ...

    def log(self, metrics: dict[str, float]) -> None:
        """Log one step's metrics."""
        ...

    def finish(self) -> None:
        """End the run and send what is left."""
        ...


@contextmanager
def tracked(
    project: str,
    name: str,
    config: Mapping[str, object] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    backend: Backend | None = None,
) -> Generator[Log]:
    """Yield a ``log(metrics)`` for one run of ``project``, a no-op unless ``GEORESET_TRACKIO`` is set."""
    space = (os.environ if environ is None else environ).get(SPACE_VARIABLE)
    if not space:
        yield untracked
        return
    run = _Run(backend or _trackio())
    run.start(project=project, name=name, space_id=space, config=dict(config or {}))
    try:
        yield run.log
    finally:
        run.finish()


class _Run:
    """One Trackio run that stops logging, instead of failing the job, at its first error."""

    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self._live = False  # pragma: no mutate (None is as false)

    def start(self, **options: object) -> None:
        try:
            self._backend.init(**options)
        except Exception as error:  # noqa: BLE001 (any failure leaves the job untracked, never failed)
            _warn("not tracking this run", error)
        else:
            self._live = True

    def log(self, metrics: Mapping[str, float]) -> None:
        if self._live:
            self._attempt("log", lambda: self._backend.log(dict(metrics)))

    def finish(self) -> None:
        if self._live:
            self._attempt("finish", self._backend.finish)

    def _attempt(self, step: str, call: Callable[[], None]) -> None:
        try:
            call()
        except Exception as error:  # noqa: BLE001 (any failure stops the logging, never the job)
            self._live = False  # pragma: no mutate (None is as false)
            _warn(f"{step} failed", error)


def untracked(metrics: Mapping[str, float]) -> None:
    """Log nothing: the default ``log`` of a function that a tracked job passes its own ``log``."""


def _warn(what: str, error: Exception) -> None:
    print(f"trackio: {what} ({type(error).__name__}: {error})", file=sys.stderr)  # noqa: T201


def _trackio() -> Backend:
    import trackio  # noqa: PLC0415 (only the jobs that track need it installed)

    return cast("Backend", trackio)  # pragma: no mutate (types only)
