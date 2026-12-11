"""Deterministic stand-ins for generation backends, used by runner and prompt tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from xx_to_en.backends import GenerationResult, PromptInput
from xx_to_en.config import ModelConfig


class FakeBackend:
    """Returns the prompt's last paragraph (the source) in upper case, cut to the token budget.

    Records every call so tests can check how many generations were actually requested, and keeps
    the chat messages of the last ``render_chat`` call so prompt builders can be checked.
    """

    def __init__(self) -> None:
        self.generate_calls: list[int] = []
        self.last_messages: list[dict[str, Any]] = []
        self.last_chat_kwargs: dict[str, Any] = {}

    def render_chat(self, messages: Sequence[dict[str, Any]], chat_kwargs: dict[str, Any]) -> str:
        self.last_messages = [dict(message) for message in messages]
        self.last_chat_kwargs = dict(chat_kwargs)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(
        self, inputs: Sequence[PromptInput], max_new_tokens: Sequence[int]
    ) -> list[GenerationResult]:
        self.generate_calls.append(len(inputs))
        results = []
        for item, budget in zip(inputs, max_new_tokens, strict=True):
            source = item.text.split("\n\n")[-1]
            words = source.upper().split()[:budget]
            results.append(GenerationResult(text=" ".join(words), output_tokens=len(words)))
        return results


def toy_model(prompt: str = "generic_chat") -> ModelConfig:
    """A minimal valid model config with the given prompt format."""
    return ModelConfig.model_validate(
        {
            "name": "toy-model",
            "hf_repo": "org/toy-model",
            "family": "toy",
            "params_b": 1.0,
            "active_params_b": 1.0,
            "license": "apache-2.0",
            "access": "open",
            "backend": "vllm",
            "prompt": prompt,
            "thinking": "not_applicable",
            "dtype": "bfloat16",
            "tensor_parallel": 1,
            "gpu_memory_gb_min": 8,
            "trust_remote_code": False,
            "official_languages": ["fra_Latn"],
        }
    )
