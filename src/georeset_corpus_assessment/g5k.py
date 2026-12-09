"""Grid'5000 calls of the controller: ssh to the frontends, OAR, rsync.

Every call goes through one ``Runner`` so tests can record the commands
instead of running them. The controller itself runs in a CPU job on the home
site and reaches every site, the home site included, through its frontend.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from georeset_corpus_assessment.controller import SiteView, parse_jobs, worker_name

if TYPE_CHECKING:
    from pathlib import Path

WORKER_WALLTIME = "3:00"
LOGS = (
    "georeset-logs/GeoReSeT-Corpus-Assessment"  # every GeoReSeT repository logs under ~/georeset-logs/<repo>
)


class CommandError(RuntimeError):
    """A remote command failed."""


class Runner(Protocol):  # pragma: no mutate block (signatures only)
    """Run a command and return its standard output, or raise CommandError."""

    def __call__(self, command: list[str]) -> str:
        """Run ``command``."""
        ...


@dataclass(frozen=True)
class Grid:
    """Remote operations on the sites, all relative to one root folder in each home."""

    run: Runner
    root: str = "gr-eval"

    def ssh(self, site: str, command: str) -> str:
        """Run a shell command on a site frontend."""
        return self.run(["ssh", f"{site}.grid5000.fr", command])

    def siteops(self, site: str, command: str, argument: str = "") -> dict[str, Any]:
        """Run one queue operation on a site and return its JSON answer."""
        line = (
            f"PYTHONPATH={self.root}/code/src python3 -m "
            f"georeset_corpus_assessment.siteops {self.root} {command} {argument}"
        )
        return json.loads(self.ssh(site, line.strip()))

    def view(self, site: str) -> SiteView:
        """Return what a site reports."""
        found = self.siteops(site, "snapshot")
        return SiteView(
            queue=frozenset(found["queue"]),
            claimed={job: frozenset(items) for job, items in found["claimed"].items()},
            outbox=frozenset(found["outbox"]),
            jobs=parse_jobs(found["jobs"], self.root),
        )

    def submit(self, site: str, cluster: str) -> bool:
        """Submit one GPU worker on a cluster; return False when OAR refuses it."""
        command = [
            "oarsub",
            "-q",
            "abaca",
            "-n",
            worker_name(cluster, self.root),
            "-p",
            f"cluster='{cluster}'",
            "-l",
            f"gpu=1,walltime={WORKER_WALLTIME}",
            "-O",
            f"{LOGS}/%jobid%.out",
            "-E",
            f"{LOGS}/%jobid%.err",
            f"GR_ROOT={self.root} bash {self.root}/code/scripts/g5k/worker.sh",
        ]
        try:
            output = self.ssh(site, shlex.join(command))
        except CommandError:
            return False
        return "OAR_JOB_ID=" in output

    def cancel(self, site: str, job_ids: list[int]) -> None:
        """Cancel jobs on a site."""
        self.ssh(site, shlex.join(["oardel", *map(str, job_ids)]))

    def collect(self, site: str, results: Path) -> None:
        """Copy a site's finished results into the central results folder."""
        self.run(
            [
                "rsync",
                "-a",
                "--ignore-existing",
                "--exclude=.*",
                f"{site}.grid5000.fr:{self.root}/outbox/",
                f"{results}/",
            ]
        )


def home_relative(root: Path, home: Path) -> str:
    """Return a pool root as the sites see it: its path under the home folder."""
    return str(root.relative_to(home))


def apply_items(grid: Grid, site: str, command: str, items: list[int]) -> None:
    """Send one enqueue or dequeue, skipping empty lists."""
    if items:
        grid.siteops(site, command, ",".join(map(str, items)))
