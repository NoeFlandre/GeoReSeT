"""OAR commands on the Grid'5000 frontends, over ssh.

Read-only commands (``oarnodes``, ``oarstat``, ``usagepolicycheck``) plus ``oarsub`` and ``oardel`` for the
dispatcher's own jobs.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from georeset_common.dispatch.oarnodes import count_free

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Mapping

OAR_ID = re.compile(r"OAR_JOB_ID=(\d+)")
# States of a job that holds or will soon hold resources; Hold, Error and Terminated do not.
ACTIVE_STATES = frozenset({"Waiting", "toLaunch", "Launching", "Running", "Finishing", "toAckReservation"})


@dataclass(frozen=True)
class Job:
    """One of the user's OAR jobs on a site."""

    id: int
    name: str
    state: str
    besteffort: bool


def ssh(site: str, command: str) -> str:
    """Run a command on a site's frontend; return its output without the login banner's lines."""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", site, command],
        capture_output=True,
        text=True,
        timeout=300,  # at most five minutes, without a prompt
        check=False,
    )
    return "\n".join(line for line in result.stdout.splitlines() if "bashrc" not in line)


def free_gpus(site: str) -> Counter[str]:
    """Free GPUs per ``cluster|gpu_model`` on a site."""
    return count_free(ssh(site, "oarnodes 2>/dev/null"))


def parse_jobs(text: str) -> list[Job]:
    """Active jobs from ``oarstat -u -J`` output."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return []
    jobs = [_job(entry) for entry in raw.values()]
    return [job for job in jobs if job.state in ACTIVE_STATES]


def _job(entry: dict[str, Any]) -> Job:
    return Job(
        int(entry["id"]), entry.get("name") or "", entry["state"], "besteffort" in entry.get("types", [])
    )


def user_jobs(site: str) -> list[Job]:
    """The user's active jobs on a site, whichever tool submitted them."""
    return parse_jobs(ssh(site, "oarstat -u -J 2>/dev/null"))


def cancel(site: str, job_id: int) -> None:
    """Delete one of the user's jobs."""
    ssh(site, f"oardel {job_id} >/dev/null 2>&1")


def submit_command(
    name: str, cluster: str, queue: str, *, minutes: int, env: Mapping[str, str], command: str
) -> str:
    """The ``oarsub`` line for one single-GPU job; logs go to ``$HOME/jobs``."""
    variables = " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(env.items()))
    queue_flag = " -q besteffort" if queue == "besteffort" else ""
    return (
        f"mkdir -p $HOME/jobs && oarsub -n {name} -p \"cluster='{cluster}'\"{queue_flag} "
        f"-l gpu=1,walltime={minutes // 60}:{minutes % 60:02d} "
        f'-O "$HOME/jobs/{name}.%jobid%.out" -E "$HOME/jobs/{name}.%jobid%.err" '
        f"{shlex.quote(f'{variables} {command}')}"
    )


def submit(site: str, line: str) -> int | None:
    """Submit an ``oarsub`` line on a site; return the job id, or None when OAR refused it."""
    match = OAR_ID.search(ssh(site, line))
    return int(match.group(1)) if match else None


def ready(site: str, check: str) -> bool:
    """True when ``check`` succeeds on the site's frontend (its code checkout exists, say)."""
    return "ready" in ssh(site, f"{check} && echo ready")


def usage(site: str) -> str:
    """The last line of the site's usage-policy check, for the log."""
    return ssh(site, "usagepolicycheck --sites " + site + " 2>&1 | tail -1")
