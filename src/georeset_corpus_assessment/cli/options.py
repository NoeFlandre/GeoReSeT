"""The options the commands share, and choices that fail as usage errors (exit 2)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import typer

from georeset_corpus_assessment import settings

if TYPE_CHECKING:
    from collections.abc import Callable


def _one_of(choices: tuple[str, ...]) -> Callable[[str], str]:
    """A parser that accepts only ``choices``: a usage error (exit 2) names them otherwise."""

    def parse(value: str) -> str:
        if value not in choices:
            raise typer.BadParameter(f"{value!r} is not one of {', '.join(choices)}")
        return value

    return parse


def choice(choices: tuple[str, ...], *flags: str, help_text: str | None = None) -> typer.models.OptionInfo:
    """Return an option that accepts only ``choices``, listed as its metavar."""
    option = typer.Option(*flags, parser=_one_of(choices), metavar="|".join(choices), help=help_text)
    return cast("typer.models.OptionInfo", option)  # pragma: no mutate (types only)


ROUNDS = tuple(settings.LABELLING_ROUNDS)


TASKS = ("eunis", "worldcover")


Root = Annotated[Path, typer.Option(help="The run root")]


Folder = Annotated[Path, typer.Option()]


Workers = Annotated[int, typer.Option()]


Round = Annotated[str, choice(ROUNDS, "--round")]


Snapshot = Annotated[Path, typer.Option(help="Local copy of the published files")]


Pending = Annotated[list[str] | None, typer.Option(help="A run still to come; repeat for each")]
