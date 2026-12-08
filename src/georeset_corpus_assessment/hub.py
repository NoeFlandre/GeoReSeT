"""Hub downloads that wait out transient failures (``georeset_corpus_assessment.retry``).

A rate limit (429), a server error (5xx) or a dropped connection is retried, so jobs stay under the
account's rate limits; a missing file is raised at once.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from georeset_corpus_assessment import retry


def snapshot(
    repo: str,
    patterns: list[str],
    *,
    revision: str | None = None,
    local_dir: Path | None = None,
    max_workers: int = 8,
) -> Path:
    """Download the files of the dataset ``repo`` that match ``patterns``, once; return the folder."""
    return Path(
        retry.retry(
            lambda: snapshot_download(
                repo,
                repo_type="dataset",
                revision=revision,
                allow_patterns=patterns,
                local_dir=local_dir,
                max_workers=max_workers,
            )
        )
    )


def download(repo: str, filename: str, *, revision: str | None = None, repo_type: str = "dataset") -> Path:
    """Download one file of ``repo`` into the Hub cache; return its path."""
    return Path(retry.retry(lambda: hf_hub_download(repo, filename, repo_type=repo_type, revision=revision)))
