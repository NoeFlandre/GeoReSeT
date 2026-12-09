"""Verdicts from thinking-mode generations.

The LFM2.5 chat template ends the generation prompt with ``<think>``, so a finished generation reads
``<reasoning></think><answer>``. Gemma opens its own thinking with ``<|channel>`` and closes it with
``<channel|>``, or skips it and answers at once. Only the answer region after the last close marker is
parsed; the reasoning restates the rubric and mentions both labels.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

_LABEL = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_EXACT = re.compile(r"^\W*(yes|no)\W*$", re.IGNORECASE)
_LEADING = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)
_INPUT_TOO_LONG = re.compile(r"^luf_failure:input_too_long:(\d+)(?:\+(\d+))?(>=|>)(\d+)$")
# Answers in the sentence's language instead of English; counted, never mapped.
_FOREIGN = re.compile(
    r"^\W*(oui|non|ja|nein|nee|sí|si|não|nao|sim|да|нет|是|否|はい|いいえ|evet|hayır|tak|nie)\W*$",  # noqa: RUF001
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Markers:
    """How a model's output opens and closes its thinking; ``open`` is None when the template opens it."""

    open: str | None
    close: str


LFM = Markers(open=None, close="</think>")
GEMMA = Markers(open="<|channel>", close="<channel|>")


class Decision(StrEnum):
    """The label read from an answer, or ``failed`` when none can be read."""

    YES = "yes"
    NO = "no"
    FAILED = "failed"


class ParseMode(StrEnum):
    """Where in the answer the label was found."""

    EXACT = "exact"
    LEADING = "leading"
    LAST = "last"


class Answer(StrEnum):
    """How the model reached its label: after thinking, without thinking, or forced after the budget."""

    REASONED = "reasoned"
    DIRECT = "direct"
    FORCED = "forced"


class Failure(StrEnum):
    """Why no label could be read from an answer."""

    INPUT_TOO_LONG = "input_too_long"
    TRUNCATED = "truncated"
    UNCLOSED_THINK = "unclosed_think"
    EMPTY = "empty"
    AMBIGUOUS = "ambiguous"
    NON_ENGLISH_TOKEN = "non_english_token"  # noqa: S105  a failure name, not a secret
    NO_LABEL = "no_label"


@dataclass(frozen=True, slots=True)
class Verdict:
    """A parsed answer: its decision, and how it was found or why it failed."""

    decision: Decision
    mode: ParseMode | None = None
    failure: Failure | None = None
    answer: Answer | None = None


def _failed(reason: Failure) -> Verdict:
    return Verdict(Decision.FAILED, failure=reason)


def _is_input_too_long(raw: str) -> bool:
    match = _INPUT_TOO_LONG.fullmatch(raw)
    if match is None:
        return False
    input_tokens = int(match.group(1))
    max_new_tokens = match.group(2)
    requested_tokens = input_tokens + int(max_new_tokens or 0)
    operator = match.group(3)
    context_limit = int(match.group(4))
    if operator == ">":
        return requested_tokens > context_limit
    return max_new_tokens is None and requested_tokens >= context_limit


def parse_generation(raw: str, *, truncated: bool, markers: Markers = LFM) -> Verdict:
    """Recover ``yes``/``no`` from a thinking-mode generation, or say why not."""
    cut = _cut(raw, truncated=truncated)
    if cut is not None:
        return cut
    if markers.close in raw:
        return _marked(parse_answer(raw.rsplit(markers.close, 1)[1].strip()), Answer.REASONED)
    if markers.open is None or raw.lstrip().startswith(markers.open):
        return _failed(Failure.UNCLOSED_THINK)
    return _marked(parse_answer(raw.strip()), Answer.DIRECT)


def _cut(raw: str, *, truncated: bool) -> Verdict | None:
    """The failure of a generation that stopped before its answer: too long a prompt, or no tokens left."""
    if _is_input_too_long(raw):
        return _failed(Failure.INPUT_TOO_LONG)
    return _failed(Failure.TRUNCATED) if truncated else None


def parse_forced(answer: str) -> Verdict:
    """Parse the answer the model gave once its reasoning was closed for it at the token budget."""
    return _marked(parse_answer(answer.strip()), Answer.FORCED)


def _marked(verdict: Verdict, answer: Answer) -> Verdict:
    if verdict.decision is Decision.FAILED:
        return verdict
    return Verdict(verdict.decision, verdict.mode, answer=answer)


def parse_answer(answer: str) -> Verdict:
    """Parse the answer region: exact, then leading, then a single distinct label."""
    if not answer:
        return _failed(Failure.EMPTY)
    return _anchored(answer) or _by_labels(answer)


def _anchored(answer: str) -> Verdict | None:
    for pattern, mode in ((_EXACT, ParseMode.EXACT), (_LEADING, ParseMode.LEADING)):
        match = pattern.search(answer)
        if match:
            return Verdict(Decision(match.group(1).lower()), mode)
    return None


def _by_labels(answer: str) -> Verdict:
    labels = {m.lower() for m in _LABEL.findall(answer)}
    if len(labels) == 1:
        return Verdict(Decision(labels.pop()), ParseMode.LAST)
    if labels:
        return _failed(Failure.AMBIGUOUS)
    foreign = _FOREIGN.search(answer)
    return _failed(Failure.NON_ENGLISH_TOKEN if foreign else Failure.NO_LABEL)
