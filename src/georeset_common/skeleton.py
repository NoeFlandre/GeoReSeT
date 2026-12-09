"""Lock a dataset card's structure: its skeleton is its headings and table columns, in order.

A card's prose lives in its template and its numbers come from the data; what readers navigate by is
its structure. The skeleton keeps that structure and nothing else: each heading with its level, and
the header row of each table, with every number written ``N``. Front matter and code blocks are left
out. A repository commits its card's skeleton as a snapshot, and its publisher and CI refuse a card
whose skeleton differs: a structural change then needs a deliberate update of the snapshot.

Usage, standard library only::

    python -m georeset_common.skeleton write README.md dataset/card.skeleton
    python -m georeset_common.skeleton check README.md dataset/card.skeleton  # exits 1 on a change
"""

import difflib
import re
import sys
from pathlib import Path

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_CODE = re.compile(r"^```.*?^```[^\n]*$", re.MULTILINE | re.DOTALL)
_HEADING = re.compile(r"^#{1,6} \S")
_RULE = re.compile(r"^\|[\s:|-]+\|$")  # a table's |---|:--:| line
_NUMBER = re.compile(r"\d[\d,.]*")


def _cells(row: str) -> str:
    """A table row with its cells trimmed: ``| a | b |``."""
    return "| " + " | ".join(cell.strip() for cell in row.strip().strip("|").split("|")) + " |"


def _structural(line: str, following: str) -> bool:
    """Whether ``line`` is a heading, or a table's header row (the line above its ``|---|`` rule)."""
    return bool(_HEADING.match(line)) or (line.startswith("|") and bool(_RULE.match(following.strip())))


def skeleton(card: str) -> str:
    """The headings and table header rows of ``card``, one per line, numbers written ``N``."""
    lines = _CODE.sub("", _FRONT_MATTER.sub("", card)).splitlines()
    kept = [
        _cells(line) if line.startswith("|") else line.strip()
        for line, following in zip(lines, [*lines[1:], ""], strict=True)
        if _structural(line, following)
    ]
    return "".join(f"{_NUMBER.sub('N', line)}\n" for line in kept)


def changes(card: str, snapshot: str) -> list[str]:
    """The diff from ``snapshot`` to the skeleton of ``card``; empty when the structure is unchanged."""
    diff = difflib.unified_diff(
        snapshot.splitlines(), skeleton(card).splitlines(), "snapshot", "card", lineterm=""
    )
    return list(diff)


def main(argv: list[str]) -> int:
    """Entry point: ``write CARD SNAPSHOT`` saves the card's skeleton; ``check CARD SNAPSHOT`` compares."""
    command, card_path, snapshot_path = argv
    card = Path(card_path).read_text(encoding="utf-8")
    snapshot = Path(snapshot_path)
    if command == "write":
        snapshot.write_text(skeleton(card), encoding="utf-8")
        return 0
    found = changes(card, snapshot.read_text(encoding="utf-8"))
    for line in found or [f"{card_path} keeps the structure of {snapshot_path}"]:
        print(line)  # noqa: T201
    return 1 if found else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
