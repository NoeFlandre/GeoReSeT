"""The ``aef-*`` commands of experiment E0: text on top of AlphaEarth satellite embeddings."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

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
from georeset_corpus_assessment.alphaearth.features import FEATURE_SETS
from georeset_corpus_assessment.alphaearth.places import (
    PLACES,
    PLACES_FILE,
    ROUNDS,
    SELECTION_FILE,
    SHAPES,
    SPLIT_SEEDS,
    corpus_patterns,
    read_corpus,
    select_places,
    split_counts,
    write_selection,
)
from georeset_corpus_assessment.alphaearth.probe import CLASSIFIERS, EPOCHS, SIZES, Grid, run_experiment
from georeset_corpus_assessment.alphaearth.text import (
    DEFINITIONS,
    VECTOR_PATTERNS,
    build_texts,
    describe,
    read_stored,
    read_texts,
    text_patterns,
    write_texts,
)
from georeset_corpus_assessment.card import IMAGE_ENV
from georeset_corpus_assessment.cli.hub_io import eunis_legend
from georeset_corpus_assessment.cli.options import Root, choice
from georeset_corpus_assessment.legend import load_legend

if TYPE_CHECKING:
    from georeset_corpus_assessment.embedding import Encode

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


def _chosen[T](values: list[T] | None, default: Iterable[T]) -> tuple[T, ...]:
    """Return the values given on the command line, or every default one."""
    return tuple(values) if values else tuple(default)


@app.command("aef-probe", help="E0: fit and score the linear and MLP probes, logged to Trackio (CPU)")
def _aef_probe(
    root: Root,
    features: Annotated[
        list[str] | None, choice(tuple(FEATURE_SETS), "--features", help_text="A feature set; repeat (all)")
    ] = None,
    definition: Annotated[
        list[str] | None,
        choice(DEFINITIONS, "--definition", help_text="A relevance definition; repeat (all)"),
    ] = None,
    classifier: Annotated[
        list[str] | None, choice(CLASSIFIERS, "--classifier", help_text="A classifier; repeat (both)")
    ] = None,
    seed: Annotated[
        list[int] | None, typer.Option(help="A split seed; repeat (42, 43, 44)", metavar="<int>")
    ] = None,
    size: Annotated[
        list[str] | None, choice(tuple(SIZES), "--size", help_text="A train size; repeat (all)")
    ] = None,
    epochs: Annotated[int, typer.Option(help="MLP epochs")] = EPOCHS,
) -> None:
    """Make the runs of the grid from ``root``'s places and vectors, and write the results there."""
    grid = Grid(
        _chosen(features, FEATURE_SETS),
        _chosen(definition, DEFINITIONS),
        _chosen(classifier, CLASSIFIERS),
        _chosen(seed, SPLIT_SEEDS),
        _chosen(size, SIZES),
        epochs,
    )
    run_experiment(root, grid, code_commit=os.environ.get(IMAGE_ENV, ""))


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


def _encoder(model_dir: Path) -> Encode:  # pragma: no cover (GPU)
    """Return the corpus' embedding model, with the Assessment's ``embedding`` settings."""
    from georeset_corpus_assessment.embedding import VllmEncoder  # noqa: PLC0415

    return VllmEncoder(model_dir)


@app.command("aef-text", help="E0: one English text vector per place and relevance definition (CPU)")
def _aef_text(
    root: Root,
    revision: CorpusRevision = settings.SOURCE_DATASET_REVISION,
    vectors_revision: Annotated[
        str, typer.Option(help="The corpus revision to read the stored vectors at")
    ] = settings.EMBEDDINGS_REVISION,
    definition: Annotated[
        list[str] | None, choice(DEFINITIONS, "--definition", help_text="A definition to run; repeat (all)")
    ] = None,
    model_dir: Annotated[
        Path | None, typer.Option(help="Local copy of the corpus' model: embed texts with no vector (GPU)")
    ] = None,
) -> None:
    """Write ``text_<definition>.parquet`` and ``text.json`` to ``root``, for the places of ``aef-places``."""
    places = pl.read_parquet(root / PLACES_FILE, columns=["polygon_id"])
    local = hub.snapshot(settings.SOURCE_DATASET, text_patterns(), revision=revision)
    vectors = hub.snapshot(settings.SOURCE_DATASET, VECTOR_PATTERNS, revision=vectors_revision)
    run = build_texts(
        read_texts(local, places["polygon_id"]),
        places,
        definition or DEFINITIONS,
        lambda needed: read_stored(vectors, needed),
        None if model_dir is None else _encoder(model_dir),
    )
    write_texts(run, root, revision=revision, vectors_revision=vectors_revision)
    say(f"texts: {run.vectors['texts']:,}, no stored vector: {run.vectors['missing']:,}")
    for name, table in run.tables.items():
        found = describe(table)
        bins = ", ".join(f"{label}: {count:,}" for label, count in found["bins"].items())
        say(
            f"{name}: {found['places']:,} places, {found['sentences']:,} sentences, "
            f"{found['translated_share']:.1%} translated; sentences per place {bins}"
        )
