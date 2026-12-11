"""Grid'5000 runs of the text quality audit: Hub reads, sampling and scoring.

Each dataset is read at its pinned revision, sampled per source and language in
one pass over its files, and scored with GlotLID. The Hub calls and the fastText
binding are the only untested lines. Jobs run them through ``scripts/g5k/quality.sh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

import polars as pl
from huggingface_hub import CommitOperationAdd, HfApi

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.comparison import splice_quality
from georeset_corpus_assessment.photos import CAPTIONERS, caption_folder, check_captioner
from georeset_corpus_assessment.publish import (
    locked,
    quality_operations,
    stale_quality_deletions,
)
from georeset_corpus_assessment.quality import CELLS, score_texts, stratified_head
from georeset_corpus_assessment.quality_report import quality_section, write_report

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from huggingface_hub import CommitOperation

    from georeset_corpus_assessment.quality import LanguageIdentifier

DATASETS = ("corpus", *(f"captions-{key}" for key in CAPTIONERS))
TEXT_COLUMNS = ("id", "text", "language", "source")


def _download(repo: str, revision: str, pattern: str) -> Path:  # pragma: no cover
    """Fetch the files matching ``pattern`` at a pinned revision, paced on HTTP 429."""
    return hub.snapshot(repo, [pattern], revision=revision, max_workers=4)


def _corpus_parts(root: Path) -> Iterator[pl.DataFrame]:
    """Yield the sentences of each corpus file, with their text, language and source."""
    for path in sorted((root / "data").rglob("*.parquet")):
        yield pl.read_parquet(path, columns=list(TEXT_COLUMNS)).filter(pl.col("text").is_not_null())


def _caption_parts(root: Path, captioner: str) -> Iterator[pl.DataFrame]:
    """Yield the captions of each shard, as texts in English, sourced by platform."""
    for path in sorted((root / "captions" / caption_folder(captioner)).rglob("*.parquet")):
        rows = pl.read_parquet(path, columns=["platform", "photo_id", "caption", "model"])
        yield (
            check_captioner(rows, captioner)
            .filter(pl.col("caption").is_not_null() & (pl.col("caption").str.len_chars() > 0))
            .select(
                pl.concat_str(
                    [pl.col("platform"), pl.col("photo_id").cast(pl.String)],
                    separator="/",
                ).alias("id"),
                pl.col("caption").alias("text"),
                pl.lit(settings.CAPTION_LANGUAGE).alias("language"),
                pl.col("platform").alias("source"),
            )
        )


def _sample(parts: Iterator[pl.DataFrame]) -> pl.DataFrame:
    """Keep the stratified head of all parts, one file at a time."""
    kept: pl.DataFrame | None = None
    for part in parts:
        pool = part if kept is None else pl.concat([kept, part])
        kept = stratified_head(pool, CELLS, settings.QUALITY_SAMPLE_SIZE, settings.SEED)
    if kept is None:
        message = "no texts to sample"
        raise ValueError(message)
    return kept


class _FastTextModel(Protocol):  # pragma: no cover
    """A fastText model, which keeps its C++ binding in ``f``."""

    f: Any


class _FastTextPairs:  # pragma: no cover
    """Read a fastText model through its binding, which returns plain pairs.

    The Python wrapper of fastText 0.9.2 calls ``np.array(..., copy=False)``,
    which NumPy 2 rejects, so the wrapper is bypassed.
    """

    def __init__(self, model: _FastTextModel) -> None:
        self._binding: Any = model.f

    def predict_pairs(self, text: str) -> list[tuple[float, str]]:
        """Return every language's (probability, label), all labels at once."""
        pairs = self._binding.predict(text, -1, 0.0, "strict")
        return cast("list[tuple[float, str]]", pairs)  # pragma: no mutate (types only)


def _language_identifier() -> LanguageIdentifier:  # pragma: no cover
    """Load the GlotLID model at its pinned revision."""
    # Only the quality extra installs fasttext; CI type-checks without it.
    import fasttext  # noqa: PLC0415  # ty: ignore[import-not-found]

    path = hub.download(
        settings.GLOTLID_MODEL, settings.GLOTLID_FILE, revision=settings.GLOTLID_REVISION, repo_type="model"
    )
    return _FastTextPairs(fasttext.load_model(str(path)))


def score_dataset(dataset: str, out_dir: Path) -> Path:
    """Sample one dataset, score the sample with GlotLID and write its scores."""
    if dataset == "corpus":
        root = _download(
            settings.SOURCE_DATASET,
            settings.SOURCE_DATASET_REVISION,
            "data/**/*.parquet",
        )
        sample = _sample(_corpus_parts(root))
    else:
        captioner = dataset.removeprefix("captions-")
        root = _download(
            settings.PHOTO_DATASET,
            settings.PHOTO_DATASET_REVISION,
            f"captions/{caption_folder(captioner)}/*.parquet",
        )
        sample = _sample(_caption_parts(root, captioner))
    scores = score_texts(
        sample["text"].to_list(),
        sample["language"].to_list(),
        _language_identifier(),
    )
    result = sample.drop("text").hstack(scores).with_columns(pl.lit(dataset).alias("dataset"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"scores-{dataset}.parquet"
    result.write_parquet(path)
    return path


def report_scores(scores_dir: Path, out_dir: Path) -> list[Path]:
    """Build the summary table and boxplots from every scores file in a folder."""
    files = sorted(scores_dir.glob("scores-*.parquet"))
    return write_report(pl.concat([pl.read_parquet(path) for path in files]), out_dir)


def publish_quality_card(report: Path) -> str:  # pragma: no cover
    """Put the text quality section into the live root card, with its figures.

    The rest of the card is kept as it is, and the commit is refused if the card has
    moved since it was read.
    """
    api = HfApi()
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    readme = hub.download(settings.RESULTS_DATASET, "README.md", revision=head).read_text(encoding="utf-8")
    existing = api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=locked(card_operations(readme, report, existing)),
        commit_message="Add the text quality audit to the root card",
        parent_commit=head,
    )
    return info.oid


def card_operations(readme: str, report: Path, existing: Iterable[str]) -> list[CommitOperation]:
    """Return the root card with the quality section, the report's files, and the stale ones' deletions."""
    card = splice_quality(readme, quality_section(pl.read_csv(report / "summary.csv")))
    uploads = quality_operations(report)
    return [
        CommitOperationAdd("README.md", card.encode("utf-8")),
        *uploads,
        *stale_quality_deletions(existing, keep=[op.path_in_repo for op in uploads]),
    ]
