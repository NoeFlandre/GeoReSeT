"""Translate segments with one model: vLLM for the chat and translation LLMs, the corpus's pipeline for NLLB.

Decoding is greedy with seed 0, and a translation may generate three times its source's tokens, at least 32
and at most 2,048 (``translate.checks.budget``). NLLB runs exactly as it translated the corpus
(``pampa_corpus.translate``): CTranslate2 in float16, the corpus's own language codes (Chinese by script,
Serbian Latin transliterated to Cyrillic), and outputs capped at 1,020 tokens, the model's last position.
A language NLLB does not know (``fry_Latn``) gets no translation, as in the corpus.

Each function returns the generation columns of the segments it translated, and ``provenance`` the run's.
"""

import os
import platform
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any, Protocol

import polars as pl
from pampa_common.layout import code_commit

from pampa_corpus.translate import languages, worker
from pampa_corpus.translation_benchmark import prompts
from pampa_corpus.translation_benchmark.config import Model

MAX_MODEL_LEN, SEED = 4096, 0
GENERATED = {
    "hypothesis": pl.String,
    "raw_hypothesis": pl.String,
    "finish_reason": pl.String,
    "output_tokens": pl.Int64,
    "max_new_tokens": pl.Int64,
    "prompt_sha256": pl.String,
}


class Llm(Protocol):
    """A vLLM engine."""

    def get_tokenizer(self) -> Any:  # noqa: ANN401 (the model's own tokenizer class)
        """The model's tokenizer."""
        ...

    def generate(
        self, prompts: list[dict[str, list[int]]], params: list[Any], *, use_tqdm: bool
    ) -> list[Any]:
        """One request output per prompt, in order."""
        ...


def engine(model: Model) -> Llm:  # pragma: no cover (needs a GPU)
    """The model on vLLM, with its settings."""
    from vllm import LLM

    options = {"max_num_seqs": model.max_num_seqs, "gpu_memory_utilization": model.gpu_memory_utilization}
    return LLM(
        model=model.hub_id,
        revision=model.revision,
        dtype=model.dtype,
        trust_remote_code=model.trust_remote_code,
        seed=SEED,
        max_model_len=MAX_MODEL_LEN,
        **{k: v for k, v in options.items() if v is not None},
    )


def _greedy(budget: int, stop: tuple[str, ...]) -> Any:  # noqa: ANN401  # pragma: no cover (needs vLLM)
    from vllm import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=budget, stop=list(stop) or None)


def with_vllm(
    llm: Llm,
    model: Model,
    segments: pl.DataFrame,
    codes: dict[str, str],
    sampling: Callable[[int, tuple[str, ...]], Any] = _greedy,
) -> pl.DataFrame:
    """Translate ``segments`` with ``llm``, ``codes`` giving each language's prompt code."""
    tokenizer = llm.get_tokenizer()
    rows = segments.select("corpus_lang", "source").iter_rows()
    made = [prompts.prompt(model.prompt, tokenizer, source, codes.get(lang)) for lang, source in rows]
    budgets = [prompts.budget(tokenizer, source) for source in segments["source"]]
    ids = [{"prompt_token_ids": tokenizer.encode(p.text, add_special_tokens=p.special_tokens)} for p in made]
    params = [sampling(b, p.stop) for b, p in zip(budgets, made, strict=True)]
    outputs = [request.outputs[0] for request in llm.generate(ids, params, use_tqdm=False)]
    generated = {
        "hypothesis": [prompts.clean(o.text) for o in outputs],
        "raw_hypothesis": [o.text for o in outputs],
        "finish_reason": [o.finish_reason or "" for o in outputs],
        "output_tokens": [len(o.token_ids) for o in outputs],
        "max_new_tokens": budgets,
        "prompt_sha256": [p.sha256 for p in made],
    }
    return segments.with_columns(pl.DataFrame(generated, schema=GENERATED))


def with_nllb(nllb: worker.Engine, segments: pl.DataFrame) -> pl.DataFrame:
    """Translate ``segments`` as the corpus does, without the languages NLLB does not know."""
    coded = segments.with_columns(
        code=languages.nllb(pl.col("corpus_lang"), pl.col("source")),
        text=languages.model_text(pl.col("corpus_lang"), pl.col("source")),
    ).filter(pl.col("code").is_not_null())
    parts = []
    for (code,), group in coded.group_by("code", maintain_order=True):
        texts = group["text"].to_list()
        outputs, budgets, _ = worker.translate_group(nllb, texts, str(code))
        tokens = [o.tokens for o in outputs]
        generated = {
            "hypothesis": [o.text for o in outputs],
            "raw_hypothesis": [o.text for o in outputs],
            "finish_reason": ["length" if t >= b else "stop" for t, b in zip(tokens, budgets, strict=True)],
            "output_tokens": tokens,
            "max_new_tokens": budgets,
            "prompt_sha256": [prompts.Prompt(f"{code}\n{text}").sha256 for text in texts],
        }
        parts.append(group.drop("code", "text").with_columns(pl.DataFrame(generated, schema=GENERATED)))
    return pl.concat(parts) if parts else segments.clear().with_columns(pl.DataFrame(schema=GENERATED))


def provenance(model: Model, gpu: str, software: Sequence[str]) -> dict[str, Any]:
    """The run's columns: the model and its settings, decoding, software, machine and code."""
    nllb = model.prompt == "nllb_tag"
    return {
        "cached": False,
        "model_repo": model.hub_id,
        "model_revision": model.revision,
        "prompt_template": model.prompt,
        "prompt_version": prompts.NLLB_PROMPT_VERSION if nllb else prompts.PROMPT_VERSION,
        "decoding": "greedy",
        "seed": SEED,
        "budget_ratio": 3.0,
        "budget_floor": 32,
        "budget_ceiling": worker.MAX_OUTPUT_TOKENS if nllb else 2048,
        "thinking": model.thinking,
        "dtype": model.dtype,
        "backend": "ctranslate2" if nllb else "vllm",
        "software": "; ".join(f"{name}={version(name)}" for name in software),
        "gpu": gpu,
        "node": platform.node(),
        "job_id": os.environ.get("OAR_JOB_ID", ""),
        "code_commit": code_commit(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
