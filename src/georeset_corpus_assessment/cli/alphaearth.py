"""The ``aef-*`` commands of experiment E0: text on top of AlphaEarth satellite embeddings."""

from __future__ import annotations

from typing import Annotated

import typer
from georeset_common.log import say

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.alphaearth.places import (
    PLACES,
    ROUNDS,
    corpus_patterns,
    read_corpus,
    select_places,
    split_counts,
    write_selection,
)
from georeset_corpus_assessment.cli.hub_io import eunis_legend
from georeset_corpus_assessment.cli.options import Root
from georeset_corpus_assessment.legend import load_legend

app = typer.Typer()

# The Corpus revision is an option until E0's is pinned (NoeFlandre/GeoReSeT-Corpus#119).
CorpusRevision = Annotated[str, typer.Option(help="The corpus commit to read")]


@app.command("aef-places", help="E0: the places, their level-1 gold and region splits (CPU)")
def _aef_places(
    root: Root,
    revision: CorpusRevision = settings.SOURCE_DATASET_REVISION,
    size: Annotated[int, typer.Option(help="Places to keep")] = PLACES,
) -> None:
    """Write ``places.parquet`` and ``places.json`` to ``root``, from one download of the corpus."""
    local = hub.snapshot(settings.SOURCE_DATASET, corpus_patterns(ROUNDS), revision=revision)
    legend = load_legend(eunis_legend(root))
    selection = select_places(read_corpus(local, ROUNDS), legend, size=size)
    write_selection(selection, root, revision=revision)
    for rule, count in selection.counts.items():
        say(f"{rule}: {count:,}")
    for seed, counts in split_counts(selection.places).items():
        say(f"split {seed}: " + ", ".join(f"{name} {count:,}" for name, count in counts.items()))
