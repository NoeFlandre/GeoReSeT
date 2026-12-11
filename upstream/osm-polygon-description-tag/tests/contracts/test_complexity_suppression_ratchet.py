from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_INLINE_SUPPRESSIONS = {"C901": 5, "PLR0912": 0, "PLR0913": 0, "PLR0915": 4}


def test_inline_complexity_noqa_suppressions_are_tracked_and_only_decrease() -> None:
    noqa_pattern = re.compile(
        r"# noqa:\s*((?:C901|PLR0912|PLR0913|PLR0915)"
        r"(?:\s*,\s*(?:C901|PLR0912|PLR0913|PLR0915))*)"
    )
    actual: Counter[str] = Counter()
    for source_dir in ("src", "tests", "scripts"):
        for path in (PROJECT_ROOT / source_dir).rglob("*.py"):
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                match = noqa_pattern.search(line)
                if match is None:
                    continue
                rules = [rule.strip() for rule in match.group(1).split(",")]
                assert "TODO(#62)" in line, f"{path}:{line_number} lacks a tracking issue"
                actual.update(rules)

    assert all(actual[rule] <= baseline for rule, baseline in BASELINE_INLINE_SUPPRESSIONS.items())
