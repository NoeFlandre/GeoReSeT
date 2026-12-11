"""Command-line entry point. Every command runs inside an OAR job on Grid'5000.

- ``prepare``: build the pool, the sentence order and the legend (CPU job, once).
- ``prepare-translated``: the translated pool of one round and task, and its English
  pool matched to the same cells, from a local copy of the corpus (CPU job).
- ``work``: answer queued items on one GPU (worker job).
- ``control``: run the controller loop until every item is done (CPU job).
- ``knn-vectors``: keep the corpus embeddings of the pool sentences (CPU job).
- ``sample-shapes``: keep the polygons of the sample, for the map of places (CPU job).
- ``knn-embed``: embed the pool sentences the corpus has no vector for (GPU job).
- ``knn``: experiment 2, split by region, search neighbours on one GPU, vote and score.
- ``knn-places``: experiment 3, the same per place (all its sentences pooled).
- ``knn-geo``: the location-only baseline of experiments 2 and 3, published (CPU job).
- ``location-card``: compare it with the text, and put the gaps into the root card.
- ``fetch``: download a pool's published answers, to rebuild its card from them.
- ``finalize``: score the results, slice them by source and write the dataset card.
- ``publish``: push the answers, metrics and card to the Hub in one commit.
- ``publish-comparison``: push every pool and the root card, then tag the release.
- ``refresh-card``: rebuild the root card from the pools already on the Hub.
- ``card-translated``: splice the translated runs' section into the live root card.
- ``landscape``: score the photo evals per landscape-score bin, per class and against
  a majority baseline, draw their charts and example photos, and publish them all in
  one commit (CPU job).
- ``shared``: score each LFM and Gemma sentence pool again on the sentences both
  samples hold, and publish the scores, in one commit (CPU job).
- ``aef-places``: experiment E0, the places, their level-1 EUNIS gold and their region
  splits, from one download of the corpus (CPU job).
- ``aef-probe``: experiment E0, fit and score the linear and MLP probes of every run of the
  grid, logged to Trackio (CPU job).
- ``aef-text``: experiment E0, one English text vector per place and relevance
  definition, from the corpus' stored vectors (CPU job; GPU to embed the missing ones).
- ``quality score``: sample one dataset and score it with GlotLID (CPU job).
- ``quality report``: summary table and boxplots of the scores (CPU job).

``georeset-assess --help`` lists the commands, and ``<command> --help`` their options.
Exit codes: 0 the command finished; 1 it failed (the traceback is in the job log);
2 a usage error, such as an unknown command, a missing option or a value out of its
choices.

The commands live in modules by step, each with its own Typer app, merged here in
the order ``--help`` lists them: ``prepare``, ``answering``, ``neighbours``,
``runs``, ``published``, ``noise_filters``, ``release``, ``alphaearth`` and ``quality_audit``.
``options``, ``hub_io`` and ``files`` hold what several of them share.
"""

from __future__ import annotations

import typer

from georeset_corpus_assessment.cli import (
    alphaearth,
    answering,
    neighbours,
    noise_filters,
    prepare,
    published,
    release,
    runs,
)
from georeset_corpus_assessment.cli.answering import CYCLE_SECONDS, IDLE_MINUTES, STOP_BEFORE_END_MINUTES
from georeset_corpus_assessment.cli.files import SHAPES_FILE
from georeset_corpus_assessment.cli.hub_io import HUB_PAUSE_S
from georeset_corpus_assessment.cli.options import (
    ROUNDS,
    TASKS,
    Folder,
    Pending,
    Root,
    Round,
    Snapshot,
    Workers,
)
from georeset_corpus_assessment.cli.prepare import POOL_COLUMNS, Runs, Translation
from georeset_corpus_assessment.cli.published import (
    PHOTO_POOL_FILES,
    PHOTO_POOLS,
    SENTENCE_PAIRS,
    SHARED_INPUTS,
)
from georeset_corpus_assessment.cli.quality_audit import quality
from georeset_corpus_assessment.cli.runs import CARD_ATTEMPTS, SOURCES_FILE

__all__ = [
    "CARD_ATTEMPTS",
    "CYCLE_SECONDS",
    "HUB_PAUSE_S",
    "IDLE_MINUTES",
    "PHOTO_POOLS",
    "PHOTO_POOL_FILES",
    "POOL_COLUMNS",
    "ROUNDS",
    "SENTENCE_PAIRS",
    "SHAPES_FILE",
    "SHARED_INPUTS",
    "SOURCES_FILE",
    "STOP_BEFORE_END_MINUTES",
    "TASKS",
    "Folder",
    "Pending",
    "Root",
    "Round",
    "Runs",
    "Snapshot",
    "Translation",
    "Workers",
    "app",
    "main",
    "quality",
]

app = typer.Typer(
    help="Evaluate the GeoReSeT corpus and photo captions against land-cover maps, one step per command.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # job logs keep the plain traceback
    rich_markup_mode=None,
)
for commands in (prepare, answering, neighbours, runs, published, noise_filters, release, alphaearth):
    app.add_typer(commands.app)
app.add_typer(quality, name="quality")


def main() -> None:
    """Run the command line: ``georeset-assess <command> [options]``."""
    app(prog_name="georeset-assess")
