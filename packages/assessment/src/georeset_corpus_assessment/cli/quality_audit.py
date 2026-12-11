"""``quality``: the text quality audit, scored, summed up and added to the root card."""

from __future__ import annotations

from typing import Annotated

import typer

from georeset_corpus_assessment.cli.options import Folder, choice
from georeset_corpus_assessment.quality_hub import (
    DATASETS,
    publish_quality_card,
    report_scores,
    score_dataset,
)

quality = typer.Typer(help="Text quality audit", no_args_is_help=True)


@quality.command("score", help="Score one sample")
def _quality_score(dataset: Annotated[str, choice(DATASETS)], out: Folder) -> None:  # pragma: no cover
    score_dataset(dataset, out)


@quality.command("report", help="Summary and boxplots")
def _quality_report(scores: Folder, out: Folder) -> None:  # pragma: no cover
    report_scores(scores, out)


@quality.command("card", help="Add the audit to the live root card, with its figures")
def _quality_card(report: Folder) -> None:  # pragma: no cover
    publish_quality_card(report)
