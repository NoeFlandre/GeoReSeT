"""Fail when any function's CRAP score reaches a threshold.

``CRAP = complexity**2 * (1 - coverage)**3 + complexity``, per function or method,
where complexity is Radon's cyclomatic complexity and coverage is the share of the
function's statements that the tests ran.

Usage: ``python -m georeset_common.crap coverage.json 6 [frozen.txt]`` after ``coverage json``.

``frozen.txt`` lists, one ``path::name`` per line (``#`` starts a comment), the functions that already scored
over the threshold when a repository adopted the gate. They pass, and the gate fails once one of them no
longer scores over it, so the list only shrinks.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from radon.complexity import cc_visit
from radon.visitors import Function as RadonFunction


@dataclass(frozen=True)
class Function:
    """One function's location, cyclomatic complexity and line coverage (0 to 1)."""

    path: str
    name: str
    line: int
    complexity: int
    coverage: float


def crap(complexity: int, coverage: float) -> float:
    """Return the CRAP score of a function."""
    return complexity**2 * (1 - coverage) ** 3 + complexity


def functions(cov: dict[str, Any]) -> list[Function]:
    """Return every function and method in a ``coverage json`` report."""
    out = []
    for path, data in cov["files"].items():
        executed, missing = set(data["executed_lines"]), set(data["missing_lines"])
        for block in cc_visit(Path(path).read_text(encoding="utf-8")):
            if isinstance(block, RadonFunction):
                body = set(range(block.lineno, block.endline + 1))
                run = len(body & executed)
                total = len(body & (executed | missing))
                hit = run / total if total else 1.0
                line, cc = block.lineno, block.complexity
                out.append(Function(path, block.fullname, line, cc, hit))
    return out


def report(
    fns: list[Function], threshold: float, frozen: frozenset[str] | set[str] = frozenset()
) -> tuple[list[str], float]:
    """Return a line per failure and the worst score.

    A function fails when it scores ``threshold`` or more and is not frozen; a frozen entry fails when no
    function by that key scores over the threshold any more.
    """
    scores = sorted(((crap(f.complexity, f.coverage), f) for f in fns), key=lambda s: -s[0])
    over = _over(scores, threshold)
    lines = [_line(*over[key]) for key in sorted(over.keys() - frozen, key=list(over).index)]
    return lines + _stale(frozen - over.keys(), threshold), scores[0][0] if scores else 0.0


def _over(scores: list[tuple[float, Function]], threshold: float) -> dict[str, tuple[float, Function]]:
    return {f"{f.path}::{f.name}": (score, f) for score, f in scores if score >= threshold}


def _line(score: float, f: Function) -> str:
    return f"CRAP {score:5.1f}  {f.path}:{f.line} {f.name}"


def _stale(keys: set[str] | frozenset[str], threshold: float) -> list[str]:
    return [f"frozen {key} scores under {threshold:g} now: delete its line" for key in sorted(keys)]


def read_frozen(path: str) -> set[str]:
    """Return the ``path::name`` keys of a frozen list, without comments and blank lines."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}


def main(argv: list[str]) -> int:
    """Print the failures and the worst score; return 1 if any."""
    cov_path, threshold = argv[0], float(argv[1])
    frozen = read_frozen(argv[2]) if len(argv) > 2 else set()  # noqa: PLR2004 - the optional third argument
    cov = json.loads(Path(cov_path).read_text(encoding="utf-8"))
    lines, worst = report(functions(cov), threshold, frozen)
    summary = f"max CRAP {worst:.1f} (threshold {threshold:g})"
    sys.stdout.write("\n".join([*lines, summary]) + "\n")
    return 1 if lines else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
