"""The ``aef-*`` commands of experiment E0: text on top of AlphaEarth satellite embeddings."""

from __future__ import annotations

import json
from typing import Annotated

import polars as pl
import typer
from georeset_common.log import say
from georeset_common.tracking import tracked

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.alphaearth.aef import (
    FOLDER,
    MAX_PIXELS,
    SEED,
    SOURCE,
    YEAR,
    fetch_index,
    plan_places,
    read_index,
    sample_zones,
    total_counts,
    with_geometry,
)
from georeset_corpus_assessment.alphaearth.places import (
    PLACES,
    PLACES_FILE,
    ROUNDS,
    SELECTION_FILE,
    SHAPES,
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

# E0's runs in the shared Trackio Space; nothing is logged unless GEORESET_TRACKIO is set.
TRACKIO_PROJECT = "GeoReSeT-AlphaEarth"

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


@app.command("aef-sample", help="E0: one AlphaEarth 2021 vector per place, zone by zone (CPU, network)")
def _aef_sample(
    root: Root,
    source: Annotated[str, typer.Option(help="The AEF annual folder: an HTTPS URL or a local copy")] = SOURCE,
    workers: Annotated[int, typer.Option(help="Processes reading the tiles")] = 16,
) -> None:
    """Write ``aef_2021/part-<zone>.parquet`` for the places of ``root``, from the corpus' polygons."""
    revision = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))["revision"]
    corpus = hub.snapshot(settings.SOURCE_DATASET, [SHAPES], revision=revision)
    shapes = pl.scan_parquet(corpus / SHAPES).select("polygon_id", "geometry").collect()
    places = with_geometry(pl.read_parquet(root / PLACES_FILE, columns=["polygon_id", "lat", "lon"]), shapes)
    tiles = read_index(fetch_index(source, root), source)
    plan = plan_places(places, tiles)
    say(f"{places.height:,} places in {len(plan)} zones, {len(tiles):,} tiles of {YEAR}")
    config = {"year": YEAR, "source": source, "places": places.height, "max_pixels": MAX_PIXELS, "seed": SEED}
    with tracked(TRACKIO_PROJECT, f"aef-sample {root.name}", config) as log:
        sample_zones(plan, root / FOLDER, workers=workers, log=log)
    totals = total_counts(root / FOLDER)
    say(
        f"kept {totals['kept']:,} of {totals['places']:,}: "
        f"too_much_nodata {totals['too_much_nodata']:,}, no_pixel {totals['no_pixel']:,}"
    )
