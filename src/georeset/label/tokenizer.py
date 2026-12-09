"""Chat-template encoding, as the labelling runs did.

The benchmark passes ``enable_thinking=False``; the LFM2.5-2.6B template ignores it and always opens
``<think>``. The same kwargs are passed, so token ids match byte for byte. Gemma's round passed
``enable_thinking=True``. For a single user turn the rendered template is ``prefix + prompt + suffix`` with a
constant prefix and suffix, so the template is rendered once and prompts are tokenized in batches with the
fast tokenizer. Text after the suffix (a reasoning to continue) is tokenized with the prompt.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

CHAT_TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": False}
SENTINEL = "\x00LUF_PROMPT\x00"
BATCH = 4096


def _tokenizer(model_id: str, revision: str) -> Any:
    from transformers import AutoTokenizer  # ty: ignore[import-not-found]  # the `tokenize` extra, CPU jobs only

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


class Encoder(Protocol):
    """Prompts (each followed by its text in ``after``, if given) -> token ids."""

    def __call__(self, prompts: Sequence[str], after: Sequence[str] | None = None) -> list[list[int]]:
        """Token ids of each rendered prompt."""
        ...


def _render(tokenizer: Any, prompt: str, template: Mapping[str, Any]) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **template,
        ),
    )


def split_template(rendered: str) -> tuple[str, str]:
    """Constant text before and after the prompt in a rendered single-turn template."""
    if rendered.count(SENTINEL) != 1:
        raise ValueError("chat template must contain the user prompt exactly once")
    prefix, suffix = rendered.split(SENTINEL)
    return prefix, suffix


def chat_encoder(model_id: str, revision: str, template: Mapping[str, Any] = CHAT_TEMPLATE_KWARGS) -> Encoder:
    """Batch encoder, rendered with ``template`` (by default the benchmark's kwargs, thinking off)."""
    tokenizer = _tokenizer(model_id, revision)
    prefix, suffix = split_template(_render(tokenizer, SENTINEL, template))

    def encode(prompts: Sequence[str], after: Sequence[str] | None = None) -> list[list[int]]:
        tails = after if after is not None else [""] * len(prompts)
        out: list[list[int]] = []
        for start in range(0, len(prompts), BATCH):
            batch = zip(prompts[start : start + BATCH], tails[start : start + BATCH], strict=True)
            texts = [prefix + p + suffix + tail for p, tail in batch]
            out.extend(list(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"])
        return out

    return encode
