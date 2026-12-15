"""The one-off move of the published dataset to the names of GeoReSeT#273 (Hub tag v2.0).

Folders name models by alias (``lfm25`` and ``gemma4`` labellers, ``lfm3_vl`` and ``gemma4`` captioners),
configs and figures are snake_case, and the tables name the answering model ``model`` and ``model_revision``
once, with the dataset read at ``source_revision``. `migrate` rewrites a download of the dataset into a new
tree with those names; nothing is recomputed. To be removed once v2.0 is tagged.
"""

from __future__ import annotations

import json
import re
import shutil
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

_SENTENCE_LFM = (re.compile(r"(sentences/(?:yes|no|matched|translated|\*)/)lfm(?![\w-])"), r"\1lfm25")
_PHOTO_LFM = (re.compile(r"(photos/)lfm(?![\w-])"), r"\1lfm3_vl")
_GEMMA = (re.compile(r"((?:sentences/(?:yes|no|matched|translated|\*)/|photos/))gemma(?![\w-])"), r"\1gemma4")
_FIGURES = (
    re.compile(r"(corpus|captions)-(length|language-confidence|lexical-diversity)\.png"),
    lambda match: match[0].replace("-", "_"),
)
_PATHS = (_SENTENCE_LFM, _PHOTO_LFM, _GEMMA, _FIGURES)
_CONFIG = re.compile(
    r"(?<![\w/.-])((?:translated|knn|places|by|gold|landscape|shared|languages|location|filters)-[a-z-]+)(?![\w./-])"
)
_COLUMNS = ((re.compile(r"`llm`"), "`model`"), (re.compile(r"\bllm_revision\b"), "model_revision"))
VERSION = "v2.0"
CAPTIONERS = {"gemma": "gemma4", "lfm": "lfm3_vl"}
_BODY_COPIES = ("model_id", "model_revision", "dataset_revision")  # the tags already hold these


def new_path(path: str) -> str:
    """Where a file of the dataset moves."""
    for pattern, replacement in _PATHS:
        path = pattern.sub(replacement, path)
    return path


def text(card: str) -> str:
    """A card or YAML text with the new paths, config names and column names."""
    card = quality_csv(new_path(card))
    card = _CONFIG.sub(lambda match: match[1].replace("-", "_"), card)
    for pattern, replacement in _COLUMNS:
        card = pattern.sub(replacement, card)
    return card


def table(frame: pl.DataFrame) -> pl.DataFrame:
    """A table with ``model`` and ``model_revision`` once, and its captioner by alias."""
    if "llm" in frame.columns:
        frame = frame.drop([name for name in _BODY_COPIES if name in frame.columns])
        frame = frame.rename({"llm": "model", "llm_revision": "model_revision"})
    if "captioner" in frame.columns:
        frame = frame.with_columns(pl.col("captioner").replace(CAPTIONERS))
    return frame


def summary(record: Mapping[str, object]) -> dict[str, object]:
    """A folder's ``summary.json`` with its captioner by alias."""
    captioner = str(record.get("captioner"))
    return {**record, "captioner": CAPTIONERS[captioner]} if captioner in CAPTIONERS else dict(record)


_CAPTION_DATASET = re.compile(r"\bcaptions-(gemma|lfm)(?=[,| ])")


def quality_csv(csv: str) -> str:
    """``quality/summary.csv``, or its table in the card, with the caption datasets named by alias."""
    return _CAPTION_DATASET.sub(lambda match: f"captions-{CAPTIONERS[match[1]]}", csv)


def _summary_text(content: str) -> str:
    return json.dumps(summary(json.loads(content)), indent=1) + "\n"


def _rewriter(relative: str) -> Callable[[str], str] | None:
    """How a text file of the dataset is renamed inside, or None for a file copied as it is."""
    if relative.endswith(".md"):
        return text
    if relative.endswith("summary.json"):
        return _summary_text
    return quality_csv if relative == "quality/summary.csv" else None


def _convert(source: Path, target: Path, relative: str) -> None:
    """Write one file of the dataset to ``target``, renamed inside where it names things."""
    rewrite = _rewriter(relative)
    if source.suffix == ".parquet":
        table(pl.read_parquet(source)).write_parquet(target)
    elif rewrite is None:
        shutil.copyfile(source, target)
    else:
        target.write_text(rewrite(source.read_text(encoding="utf-8")), encoding="utf-8")


def migrate(old: Path, new: Path) -> None:
    """Write the dataset downloaded at ``old`` to ``new`` with the new names."""
    for source in sorted(path for path in old.rglob("*") if path.is_file() and ".cache" not in path.parts):
        relative = source.relative_to(old).as_posix()
        target = new / new_path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        _convert(source, target, relative)
