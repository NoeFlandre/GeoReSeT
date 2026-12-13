"""Sections folded and replaced in a published card, every other section kept."""

from __future__ import annotations

import re


def folded(summary: str, body: str) -> str:
    """Return ``body`` folded under a ``summary`` line the reader clicks to open."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body.strip()}\n\n</details>\n"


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
