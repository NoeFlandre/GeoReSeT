"""Sections folded, placed and replaced in a published card, every other section kept."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def folded(summary: str, body: str) -> str:
    """Return ``body`` folded under a ``summary`` line the reader clicks to open."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body.strip()}\n\n</details>\n"


def folded_section(section: str) -> str:
    """Return a ``## `` section with its body folded, once: a folded one is kept."""
    heading, _, body = section.strip().partition("\n")
    if body.strip().startswith("<details>"):
        return f"{heading}\n\n{body.strip()}\n"
    return f"{heading}\n\n{folded('Show', body)}"


def place_section(card: str, section: str, anchor: str) -> str:
    """Return ``card`` with ``section`` before its ``anchor`` section, else at its end.

    An earlier copy of the section is replaced either way.
    """
    if f"\n## {anchor}\n" in card:
        return splice_section(card, section, anchor)
    heading = section.splitlines()[0]
    kept = re.sub(
        rf"\n{re.escape(heading)}\n.*?(?=^## |\Z)",
        "",
        card,
        flags=re.DOTALL | re.MULTILINE,
    )
    return f"{kept}\n{section.rstrip()}\n"


_QUALITY_PENDING = "- **Text quality audit:**"


def splice_quality(readme: str, section: str) -> str:
    """Return a published root card with the text quality ``section`` before its maps.

    The pending line for the audit is dropped (see ``splice_section``).
    """
    kept = "".join(line for line in readme.splitlines(keepends=True) if not line.startswith(_QUALITY_PENDING))
    return splice_section(kept, section)


def splice_section(readme: str, section: str, anchor: str = "Limitations") -> str:
    """Return a published card with ``section`` placed before its ``anchor`` section.

    The limitations close the root card's own content, so they are the default
    anchor: a spliced section lands after the folded results. An earlier
    copy of the section (same ``## `` heading) is replaced. Every other section of
    the card is kept as it is.
    """
    if f"\n## {anchor}\n" not in readme:
        message = f"the card has no {anchor} section to splice before"
        raise ValueError(message)
    heading = section.splitlines()[0]
    without_old = re.sub(
        rf"^{re.escape(heading)}\n.*?(?=^## )",
        "",
        readme,
        flags=re.DOTALL | re.MULTILINE,
    )
    return without_old.replace(f"\n## {anchor}\n", f"\n{section}## {anchor}\n", 1)


def pending_section(pending: Sequence[str]) -> str:
    """Return the runs still to come, one bullet each, or nothing."""
    if not pending:
        return ""
    items = "\n".join(f"- {line}" for line in pending)
    return f"\n## Pending\n\nRuns that are not published yet. This card is updated as they land.\n\n{items}\n"
