"""Fail when the mutation score falls below a floor.

The score is the share of mutants the tests caught: killed, timed out or crashed, over every mutant that ran.
Skipped mutants do not count. The floor only goes up: when the score is a point or more above it, the
verdict asks to raise it.

Usage: ``python -m tools.mutation mutants/mutmut-cicd-stats.json 0.95`` after ``mutmut export-cicd-stats``.
The same file is used, unchanged, in every GeoReSeT repository.
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Self

RAISE_STEP = 0.01  # a score this far above the floor asks to raise the floor


@dataclass(frozen=True)
class Stats:
    """The mutant counts of one mutmut run."""

    caught: int
    missed: int
    interrupted: bool

    @classmethod
    def from_json(cls, counts: dict[str, int]) -> Self:
        """Read the counts that ``mutmut export-cicd-stats`` writes; a missing count is 0."""

        def total(*names: str) -> int:
            return sum(counts.get(name, 0) for name in names)

        return cls(
            caught=total("killed", "timeout", "segfault"),
            missed=total("survived", "no_tests", "suspicious"),
            interrupted=bool(counts.get("check_was_interrupted_by_user")),
        )

    @property
    def score(self) -> float:
        """The share of mutants caught; 1 when no mutant ran."""
        ran = self.caught + self.missed
        return self.caught / ran if ran else 1.0


def verdict(stats: Stats, floor: float) -> tuple[bool, str]:
    """Return whether the run passes the floor, and the line that says so."""
    if stats.interrupted:
        return False, "the mutation run was interrupted: its score is not a result"
    line = f"mutation score {stats.score:.1%}"
    if stats.score < floor:
        return False, f"{line} is below the floor of {floor:.1%}: kill the survivors (mutmut results)"
    line += f" (floor {floor:.1%})"
    if stats.score >= floor + RAISE_STEP:
        line += f": raise MUTATION_FLOOR to {math.floor(stats.score * 100) / 100:.2f} in the Makefile"
    return True, line


def main(argv: list[str]) -> int:
    """Entry point: ``python -m tools.mutation <stats.json> <floor>``."""
    stats = Stats.from_json(json.loads(Path(argv[0]).read_text(encoding="utf-8")))
    ok, line = verdict(stats, float(argv[1]))
    print(line)  # noqa: T201
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
