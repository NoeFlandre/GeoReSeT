"""What the packages' command lines share. Standard library only.

Typer turns a ``ValueError`` raised by an option's ``parser`` into a usage error (exit 2) that names the
option, so ``one_of`` needs no Typer itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def one_of(choices: tuple[str, ...]) -> Callable[[str], str]:
    """A parser that accepts only ``choices``, and names them otherwise."""

    def parse(value: str) -> str:
        if value not in choices:
            raise ValueError(f"{value!r} is not one of {', '.join(choices)}")
        return value

    return parse
