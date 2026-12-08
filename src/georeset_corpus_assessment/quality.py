"""Reference-free text quality metrics for the audit of the corpus and the captions.

Each text gets four numbers that need no reference: its length in words and in
sentences, its lexical diversity (MTLD), its repetition (the share of its
characters in a word 3-gram already seen earlier in the text, as in Gopher) and
the GlotLID score of its labelled language. The metrics describe the data; the
audit filters nothing on them.
"""

from __future__ import annotations

import re
import string
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Protocol

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

# Outer punctuation of a word, in Latin and CJK scripts.
PUNCTUATION = (
    string.punctuation + "«»“”‘’–—…¡¿。、，：；！？「」『』（）【】"  # noqa: RUF001
)
SENTENCE_END = re.compile(r"[.!?…]+|[。！？]")  # noqa: RUF001
MTLD_THRESHOLD = 0.72
TRIGRAM = 3
LABEL_PREFIX = "__label__"
METRICS = (
    "words",
    "sentences",
    "mtld",
    "duplicate_trigram_fraction",
    "language_confidence",
)
# Languages written without spaces between words, where word counts mean nothing.
UNSPACED_LANGUAGES = frozenset({"cmn_Hani", "yue_Hani", "jpn_Jpan", "tha_Thai", "mya_Mymr", "khm_Khmr"})
# The stratified sample keeps the same number of texts in each source and language.
CELLS = ("source", "language")
SCORE_SCHEMA = {
    "words": pl.Int64,
    "sentences": pl.Int64,
    "mtld": pl.Float64,
    "duplicate_trigram_fraction": pl.Float64,
    "language_confidence": pl.Float64,
}
_KEY = "_sample_key"


class LanguageIdentifier(Protocol):  # pragma: no mutate block (signatures only)
    """The part of a language-identification model that GlotLID scoring needs."""

    def predict_pairs(self, text: str) -> Sequence[tuple[float, str]]:
        """Return a (probability, label) pair for every language of ``text``."""


def tokens(text: str) -> list[str]:
    """Return the lowercased words: whitespace-separated, outer punctuation removed."""
    stripped = (token.strip(PUNCTUATION).casefold() for token in text.split())
    return [word for word in stripped if word]


def sentence_count(text: str) -> int:
    """Count sentence-final punctuation marks; a text with words has a sentence."""
    if not text.strip():
        return 0
    return max(1, len(SENTENCE_END.findall(text)))


def _factor_count(words: Iterable[str]) -> float:
    """Count the MTLD factors of one pass, the unfinished one as a partial factor."""
    factors = 0.0
    seen: set[str] = set()
    length = 0
    for word in words:
        length += 1
        seen.add(word)
        if len(seen) / length <= MTLD_THRESHOLD:
            factors += 1
            seen.clear()
            length = 0
    if length:
        factors += (1 - len(seen) / length) / (1 - MTLD_THRESHOLD)
    return factors


def mtld(words: Sequence[str]) -> float | None:
    """Return the mean factor length, averaged over both passes; None if undefined.

    MTLD (McCarthy and Jarvis, 2010) walks through the words and closes a factor
    each time the type-token ratio falls to 0.72. It is undefined when a pass
    never closes a factor, for example when every word is different.
    """
    if not words:
        return None
    forward = _factor_count(words)
    backward = _factor_count(reversed(words))
    if forward == 0 or backward == 0:
        return None
    return (len(words) / forward + len(words) / backward) / 2


def _repeated_trigram_mask(words: Sequence[str]) -> list[bool]:
    """Mark the words that sit in a word 3-gram already seen earlier in the text."""
    seen: set[tuple[str, ...]] = set()
    mask = [False] * len(words)
    for start in range(len(words) - TRIGRAM + 1):
        gram = tuple(words[start : start + TRIGRAM])
        if gram in seen:
            mask[start : start + TRIGRAM] = [True] * TRIGRAM
        seen.add(gram)
    return mask


def duplicate_trigram_fraction(words: Sequence[str]) -> float | None:
    """Return the share of the text's characters in repeated word 3-grams.

    The Gopher duplicate n-gram fraction with n = 3, counted over word characters.
    It is 0.0 for a text with no repeated 3-gram and None for an empty text.
    """
    total = sum(len(word) for word in words)
    if total == 0:
        return None
    repeated = sum(
        len(word) for word, flagged in zip(words, _repeated_trigram_mask(words), strict=True) if flagged
    )
    return repeated / total


@dataclass(frozen=True)
class TextMetrics:
    """The audit metrics of one text; word metrics are None for unspaced languages."""

    words: int | None
    sentences: int
    mtld: float | None
    duplicate_trigram_fraction: float | None


def text_metrics(text: str, language: str) -> TextMetrics:
    """Measure one text, written in its labelled language."""
    sentences = sentence_count(text)
    if language in UNSPACED_LANGUAGES:
        return TextMetrics(None, sentences, None, None)
    words = tokens(text)
    return TextMetrics(
        len(words),
        sentences,
        mtld(words),
        duplicate_trigram_fraction(words),
    )


def glotlid_scores(model: LanguageIdentifier, text: str) -> dict[str, float]:
    """Score a text against every language of the model, keyed by language code."""
    return {
        label.removeprefix(LABEL_PREFIX): probability
        for probability, label in model.predict_pairs(text.replace("\n", " "))
    }


def label_confidence(scores: Mapping[str, float], label: str) -> float:
    """Return the score of the labelled language, 0.0 if the model lacks it."""
    return scores.get(label, 0.0)


def score_texts(
    texts: Sequence[str],
    languages: Sequence[str],
    model: LanguageIdentifier,
) -> pl.DataFrame:
    """Return the audit metrics of each text, one row per text and in order."""
    rows = [
        {
            **asdict(text_metrics(text, language)),
            "language_confidence": label_confidence(
                glotlid_scores(model, text),
                language,
            ),
        }
        for text, language in zip(texts, languages, strict=True)
    ]
    return pl.DataFrame(rows, schema=SCORE_SCHEMA)


def stratified_head(
    frame: pl.DataFrame,
    cells: Sequence[str],
    size: int,
    seed: int,
) -> pl.DataFrame:
    """Keep the first ``size`` rows of each cell in a seeded hash order.

    Each id is kept once. Because the order depends only on the id and the seed,
    the head of a union of files equals the head of the files' heads, so a sample
    can be built one file at a time.
    """
    keyed = frame.unique(subset=["id"], keep="first", maintain_order=True).with_columns(
        pl.col("id").hash(seed=seed).alias(_KEY)
    )
    return keyed.filter(pl.col(_KEY).rank("ordinal").over(cells) <= size).drop(_KEY)
