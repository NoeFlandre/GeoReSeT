"""Replace a file in one step, so a reader (another job, a rerun after a crash) never sees half of it.

``replacing(path)`` hands out a temporary file beside ``path``. When the block ends, the temporary file
replaces ``path`` in one rename. When the block raises, ``path`` stays as it was and the temporary file is
deleted. Standard library only, so the Grid'5000 helpers can use it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


@contextmanager
def replacing(path: Path) -> Generator[Path]:
    """A temporary file ``<name>.tmp`` beside ``path``: it replaces ``path`` when the block succeeds."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        yield temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(path)
