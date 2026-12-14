"""Where a build works, and the sizes of the release's shards."""

from dataclasses import dataclass
from pathlib import Path

ROWS_PER_SHARD = 1_000_000
POLYGONS_PER_SHARD = 250_000


@dataclass(frozen=True)
class Layout:
    """Where a build works: scratch files under ``work``, the release under ``out``."""

    work: Path
    out: Path
