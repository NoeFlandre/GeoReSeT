"""Hub downloads, and any call, that back off on HTTP 429, so jobs stay under the account's rate limits.

Downloads from other servers, such as the EUNIS legend on Zenodo, can also back off
on server errors (``SERVER_ERRORS``).

The package keeps its own copy of this policy: Grid'5000 jobs run it from
``code/src`` alone, where the repository's ``tools/abaca.py`` cannot be imported.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_download, snapshot_download

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

RATE_LIMITED = 429
# Transient server errors, worth retrying for downloads from outside the Hub.
SERVER_ERRORS = frozenset({RATE_LIMITED, 500, 502, 503, 504})
MAX_WAIT_S = 300.0


def with_backoff[T](
    call: Callable[[], T],
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    statuses: Collection[int] = (RATE_LIMITED,),
) -> T:
    """Call ``call``, retrying an HTTP error in ``statuses`` at most ``attempts`` times.

    The status is read from a Hub error's ``response`` or a ``urllib`` error's
    ``code``. The server's ``Retry-After`` sets the wait; otherwise it doubles from
    one second, up to five minutes. Other errors, and the last retried one, are
    raised.
    """
    for attempt in range(attempts - 1):
        try:
            return call()
        except Exception as error:
            response = getattr(error, "response", error)
            status = getattr(response, "status_code", getattr(error, "code", None))
            if status not in statuses:
                raise
            retry_after = getattr(response, "headers", {}).get("Retry-After")
            sleep(float(retry_after) if retry_after else min(MAX_WAIT_S, 2.0**attempt))
    return call()


def snapshot(
    repo: str,
    patterns: list[str],
    *,
    revision: str | None = None,
    local_dir: Path | None = None,
    max_workers: int = 8,
) -> Path:
    """Download the files of the dataset ``repo`` that match ``patterns``, once; return the folder."""
    return Path(
        with_backoff(
            lambda: snapshot_download(
                repo,
                repo_type="dataset",
                revision=revision,
                allow_patterns=patterns,
                local_dir=local_dir,
                max_workers=max_workers,
            )
        )
    )


def download(repo: str, filename: str, *, revision: str | None = None, repo_type: str = "dataset") -> Path:
    """Download one file of ``repo`` into the Hub cache; return its path."""
    return Path(with_backoff(lambda: hf_hub_download(repo, filename, repo_type=repo_type, revision=revision)))
