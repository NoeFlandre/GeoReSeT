"""``publish-comparison``: every pool and the root card in one commit, tagged when asked."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import (
    HfApi,
)

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.cli.hub_io import commit_to_hub, hub_token
from georeset_corpus_assessment.cli.options import Pending
from georeset_corpus_assessment.cli.runs import experiment_folders, variant_of
from georeset_corpus_assessment.comparison import render_comparison
from georeset_corpus_assessment.publish import (
    comparison_operations,
    legacy_deletions,
    operations,
)

app = typer.Typer()


@app.command("publish-comparison", help="Upload both pools and the comparison, one commit")
def _publish_comparison(
    roots: Annotated[
        list[Path], typer.Option("--root", help="A run root; repeat for each, the first one leads")
    ],
    pending: Pending = None,
    tag: Annotated[str, typer.Option(help="Tag the published commit, for example v1.0")] = "",
) -> None:  # pragma: no cover
    # The root card lists the pools in the order given; the first one leads.
    variants = [variant_of(root) for root in roots]
    uploads = [
        op
        for root, variant in zip(roots, variants, strict=True)
        for op in operations(root / "final", experiment_folders(root), prefix=variant.prefix)
    ]
    readme = render_comparison(variants, pending or [])
    existing = HfApi().list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    commit = commit_to_hub(
        [*uploads, *comparison_operations(readme), *legacy_deletions(existing)],
        "Publish every pool and the root card",
    )
    _tag(commit, tag)


def _tag(commit: str, tag: str) -> None:  # pragma: no cover
    """Tag the published commit, when a tag is given."""
    if tag:
        HfApi(token=hub_token()).create_tag(
            settings.RESULTS_DATASET, tag=tag, revision=commit, repo_type="dataset"
        )
