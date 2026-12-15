"""GitHub-flavoured Markdown tables, as the dataset card prints them."""

from __future__ import annotations


def table(headers: list[str], rows: list[list[str]], right: set[int] | None = None) -> str:
    """A Markdown table; the columns in `right` (default: all but the first) align right."""
    right = set(range(1, len(headers))) if right is None else right
    head = "| " + " | ".join(headers) + " |"
    rule = "|" + "|".join("---:" if i in right else "---" for i in range(len(headers))) + "|"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, rule, *body])
