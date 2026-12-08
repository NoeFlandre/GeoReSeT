"""Retry a call to the Hub, or to any HTTP server, while its failure is worth waiting out.

A failure is transient when no answer came back (an ``OSError`` such as a reset connection, a timeout or
an unknown host, as ``requests`` and ``urllib`` raise), when the server asks to slow down (429 Too Many
Requests) or when it failed (5xx). Any other answer is final and raised at once: a missing file stays
missing, a refused token stays refused. The server's ``Retry-After`` sets the wait; otherwise it doubles
from ``first_s``, up to ``MAX_WAIT_S``. Each wait is logged to standard error, so a job's log shows it.

The same file is used, unchanged, in every GeoReSeT package (``make copies`` checks it): change it in
GeoReSeT-Corpus first, then copy it.
"""

from __future__ import annotations

import sys
import time
from http import HTTPStatus
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_WAIT_S = 300.0


def status(error: BaseException) -> int | None:
    """The HTTP status of a failed request: a Hub error's ``response``, or a ``urllib`` error's ``code``."""
    found = getattr(getattr(error, "response", None), "status_code", None)
    return found if found is not None else getattr(error, "code", None)


def transient(error: BaseException) -> bool:
    """True when no answer came back, or the server answered 429 or 5xx; a missing local file is final."""
    code = status(error)
    if code is None:
        return isinstance(error, OSError) and not isinstance(error, FileNotFoundError)
    return code == HTTPStatus.TOO_MANY_REQUESTS or code >= HTTPStatus.INTERNAL_SERVER_ERROR


def _wait_s(error: BaseException, first_s: float, attempt: int) -> float:
    """The server's ``Retry-After``, else ``first_s`` doubled ``attempt`` times; never above the cap."""
    after = getattr(getattr(error, "response", None), "headers", {}).get("Retry-After")
    return min(MAX_WAIT_S, float(after) if after else first_s * 2**attempt)


def retry[T](
    call: Callable[[], T],
    *,
    attempts: int = 6,
    first_s: float = 1.0,
    sleep: Callable[[float], None] | None = None,
    again: Callable[[BaseException], bool] = transient,
) -> T:
    """Call ``call`` at most ``attempts`` times while its failure is one ``again`` accepts; return its result.

    ``sleep`` defaults to ``time.sleep``, looked up at each wait.
    """
    for attempt in range(attempts - 1):
        try:
            return call()
        except Exception as error:
            if not again(error):
                raise
            wait = _wait_s(error, first_s, attempt)
            sys.stderr.write(f"{error}: retry {attempt + 1} of {attempts - 1} in {wait:.0f} s\n")
            (sleep or time.sleep)(wait)
    return call()
