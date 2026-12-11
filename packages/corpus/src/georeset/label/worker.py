"""Label distinct texts through an engine: one request per text, as the benchmark's node runner made them."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from georeset_common.tracking import Log, untracked

from georeset.label.engine import ContextLengthExceededError
from georeset.label.records import Generation, from_sglang, input_too_long_failure, rule_decided_no
from georeset.label.text import has_no_letters

WINDOW = 64  # requests in flight at once (the engine's max_running_requests)
LOG_EVERY = 1000  # texts between two progress logs


@dataclass(frozen=True, slots=True)
class Item:
    """One text to label, with its prompt already tokenized."""

    key: str  # the text's sha256
    text: str
    input_ids: list[int]


class AsyncEngine(Protocol):
    """An engine that generates one answer from prompt token ids."""

    async def generate(
        self, input_ids: list[int], sampling: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """One answer from prompt token ids, with ``sampling`` instead of the engine's own if given."""
        ...


async def label(
    engine: AsyncEngine,
    items: Sequence[Item],
    window: int = WINDOW,
    *,
    sampling: Mapping[str, Any] | None = None,
    log: Log = untracked,
    log_every: int = LOG_EVERY,
) -> list[Generation]:
    """One generation per item, in input order, with at most ``window`` requests in flight.

    ``sampling`` replaces the engine's own sampling parameters for these items.

    Logs the texts done and left every ``log_every`` texts, and at the end.
    """
    gate = asyncio.Semaphore(window)
    done = 0

    async def one(item: Item) -> Generation:
        nonlocal done
        async with gate:
            generation = await _one(engine, item, sampling)
        done += 1
        if done % log_every == 0 or done == len(items):
            log({"texts": done, "texts_left": len(items) - done})
        return generation

    return list(await asyncio.gather(*(one(item) for item in items)))


async def _one(engine: AsyncEngine, item: Item, sampling: Mapping[str, Any] | None) -> Generation:
    if has_no_letters(item.text):
        return rule_decided_no(item.key, len(item.input_ids))
    try:
        output = await engine.generate(item.input_ids, sampling)
    except ContextLengthExceededError as exc:
        return input_too_long_failure(item.key, exc.input_tokens, exc.context_limit, exc.max_new_tokens)
    return from_sglang(item.key, output, len(item.input_ids))
