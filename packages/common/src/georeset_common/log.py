"""Job logs: one timestamped line per step, and one folder per repository that old logs leave.

``say`` is the one way a GeoReSeT job reports progress: a line on standard output, led by the UTC
time and flushed at once, so OAR's ``.out`` file shows where a long job is and when it got there.
Command-line results stay plain ``print`` or ``typer.echo`` output. Every Grid'5000 job writes its
OAR logs to ``log_dir(repo)``, ``~/georeset-logs/<repo>/<job id>.{out,err}``, on whatever site it
runs; the cleanup step of each repository then runs ``python -m georeset_common.log prune`` so that
logs older than ``KEEP_DAYS`` go. Stdlib only.
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

LOG_ROOT = "$HOME/georeset-logs"
KEEP_DAYS = 30
DAY_SECONDS = 86_400


def say(*parts: object) -> None:
    """Write one line to the job's log, led by the UTC time and flushed at once."""
    print(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}", *parts, flush=True)  # noqa: T201 (the one place jobs print)


def log_dir(repo: str) -> str:
    """Return the folder of a repository's OAR logs, for ``oarsub -O/-E``; the shell expands ``$HOME``."""
    return f"{LOG_ROOT}/{repo}"


def prune(root: Path, days: float = KEEP_DAYS) -> list[Path]:
    """Delete the files under ``root`` last written more than ``days`` ago; return them."""
    cutoff = time.time() - days * DAY_SECONDS
    old = sorted(path for path in root.rglob("*") if path.is_file() and path.stat().st_mtime < cutoff)
    for path in old:
        path.unlink()
    return old


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m georeset_common.log prune [ROOT] [--days N]``: prune the job logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prune"])
    parser.add_argument("root", nargs="?", type=Path, default=Path.home() / "georeset-logs")
    parser.add_argument("--days", type=float, default=KEEP_DAYS)
    args = parser.parse_args(argv)
    say(f"pruned {len(prune(args.root, args.days))} log files older than {args.days:g} days")


if __name__ == "__main__":  # pragma: no cover
    main()
