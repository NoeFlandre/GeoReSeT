"""One run's results: ``fetch``, ``finalize``, ``publish``, and ``card-translated`` from run roots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import polars as pl
import typer
from georeset_common.log import say
from georeset_common.world import land_rings
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
)
from huggingface_hub.errors import HfHubHTTPError

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.breakdown import (
    breakdown,
    photo_sources,
    read_answers,
    read_breakdown,
    write_breakdown,
)
from georeset_corpus_assessment.card import KnnResults, PlaceResults
from georeset_corpus_assessment.cli.files import knn_pool, read_shapes
from georeset_corpus_assessment.cli.hub_io import commit_to_hub, hub_token, kept_rows, source_files
from georeset_corpus_assessment.cli.options import Root, Snapshot
from georeset_corpus_assessment.comparison import Variant
from georeset_corpus_assessment.configs import listing, with_configs
from georeset_corpus_assessment.layout import (
    KNN_DIR,
    LLM_LANGUAGES,
    LLM_METRICS,
    LLM_PREDICTIONS,
    METRICS,
    PLACES_DIR,
    POLYGON_MAP,
    PREDICTIONS,
    SUMMARY,
)
from georeset_corpus_assessment.legend import load_legend
from georeset_corpus_assessment.publish import CardInputs, finalize, locked, operations
from georeset_corpus_assessment.record import RunRecord
from georeset_corpus_assessment.root_card import (
    hub_variant,
)
from georeset_corpus_assessment.scoring import Summary
from georeset_corpus_assessment.translated_card import splice, translation_section

if TYPE_CHECKING:
    from collections.abc import Callable

app = typer.Typer()


# Each sentence's corpus source, looked up once per run root.
SOURCES_FILE = "sources.parquet"


def finish(root: Path, *, publish: bool) -> None:
    """Score the collected run, publish it unless held, and mark the root."""
    _finalize(root)
    if publish:
        _publish(root)
    (root / ("PUBLISHED" if publish else "COLLECTED")).touch()


@app.command("fetch", help="Download the published results")
def _fetch(root: Root) -> None:  # pragma: no cover
    # The published answers become the one result item that finalize reads.
    path = f"{RunRecord.read(root).prefix}{LLM_PREDICTIONS}"
    hub.snapshot(settings.RESULTS_DATASET, [path], local_dir=root / "published")
    (root / "results").mkdir(exist_ok=True)
    (root / "published" / path).rename(root / "results" / "item-00000.parquet")


@app.command("finalize", help="Score and write the card")
def _finalize(root: Root) -> None:
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    record = RunRecord.read(root)
    pool = record.pool or knn_pool(root, ["id"]).height
    knn, places = _knn_and_places(root)
    order = pl.read_parquet(root / "order.parquet")
    sources = order.select("id", "source_text", "language") if "language" in order.columns else None
    inputs = CardInputs(
        legend,
        land_rings(),
        pool,
        landuse=record.landuse,
        knn=knn,
        places=places,
        labelling_round=record.labelling_round,
        unit=record.unit,
        captioner=record.captioner,
        source_revision=record.read_revision,
        task=record.task,
        shapes=read_shapes(root),
        sentences=record.sentences,
        sources=sources,
    )
    final = root / "final"
    metrics = finalize(root / "results", final, inputs)
    model, knn_answers = read_answers(final / LLM_PREDICTIONS, root / KNN_DIR / PREDICTIONS)
    sources = _sources(root, record, model["id"])
    write_breakdown(final, breakdown(model, knn_answers, sources, legend))
    typer.echo(metrics)


def _sources(root: Path, record: RunRecord, ids: pl.Series) -> pl.DataFrame:
    """Return each text's source: a photo's platform, or a sentence's corpus source.

    Sentence sources are read from the corpus once and kept in the run root.
    """
    if record.unit == "photo":
        return photo_sources(ids)
    path = root / SOURCES_FILE
    if not path.exists():
        _corpus_sources(ids, record.read_revision).write_parquet(path)
    return pl.read_parquet(path)


def _corpus_sources(ids: pl.Series, revision: str) -> pl.DataFrame:
    """Look up the corpus source of each sentence id, one corpus file at a time."""
    return pl.concat(
        kept_rows(name, revision, "id", ids).select("id", "source")
        for name in source_files("data/", revision)
    )


def _knn_and_places(
    root: Path,
) -> tuple[KnnResults | None, PlaceResults | None]:
    knn, places = root / KNN_DIR, root / PLACES_DIR
    return (
        _read(knn, lambda m, s: KnnResults(m, s, pl.read_parquet(knn / "regions.parquet"))),
        _read(places, PlaceResults),
    )


def variant_of(root: Path) -> Variant:
    """Return what the root card reads from a finalized run root."""
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
    run = RunRecord.read(root)
    knn, places = _knn_and_places(root)
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(root / "final" / LLM_METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=knn,
        places=places,
        polygon_map=(root / "final" / POLYGON_MAP).exists(),
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        # A pool in a land-use folder has no folder of its own on the root card.
        folder=run.prefix if run.folder else "",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
        breakdown=read_breakdown(root / "final"),
    )


@app.command("card-translated", help="Splice the translated runs' section into the root card")
def _translated_card(
    roots: Annotated[list[Path], typer.Option("--root", help="A translated run's root; repeat for each")],
    english: Annotated[
        list[str], typer.Option(help="A published folder of an English run of the whole map; repeat for each")
    ],
    snapshot: Snapshot,
) -> None:  # pragma: no cover
    """Splice the translated runs' section and configs into the live root card.

    The English runs of the whole map are read from their published folders, in
    one download. The commit names the card it read as its parent, so it is
    refused, and retried on a fresh read, when the card moved meanwhile.
    """
    runs = [variant_of(root) for root in roots]
    english_runs = _published_runs(english, snapshot)
    section = translation_section([*runs, *english_runs], _languages_of(roots))
    if not any(_splice_card(section) for _ in range(CARD_ATTEMPTS)):
        message = "the card kept moving; nothing was committed"
        raise RuntimeError(message)


def _languages_of(roots: list[Path]) -> dict[str, pl.DataFrame]:
    """Return the runs' scores per source language, by Hub folder, where kept."""
    found = {}
    for root in roots:
        path = root / "final" / LLM_LANGUAGES
        if path.exists():
            found[RunRecord.read(root).prefix.rstrip("/")] = pl.read_parquet(path)
    return found


CARD_ATTEMPTS = 5


def _published_runs(folders: list[str], snapshot: Path) -> list[Variant]:  # pragma: no cover
    """Read published runs' card inputs from one download of their score files."""
    names = (
        SUMMARY,
        f"*/{METRICS}",
        f"{KNN_DIR}/regions.parquet",
    )
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"{folder}/{name}" for folder in folders for name in names],
        local_dir=snapshot,
    )
    return [hub_variant(snapshot / folder, folder) for folder in folders]


def _splice_card(section: str) -> bool:  # pragma: no cover
    """Commit the spliced card on the current head; False when the card moved."""
    api = HfApi(token=hub_token())
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    paths = set(api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head))
    readme = hub.download(settings.RESULTS_DATASET, "README.md", revision=head)
    card = with_configs(splice(readme.read_text(encoding="utf-8"), section), listing(paths))
    try:
        api.create_commit(
            settings.RESULTS_DATASET,
            repo_type="dataset",
            operations=locked([CommitOperationAdd("README.md", card.encode("utf-8"))]),
            commit_message="Root card: the translated sentences section",
            parent_commit=head,
        )
    except HfHubHTTPError as error:
        say(f"card moved, retrying: {error}")
        return False
    return True


def _read[T](folder: Path, make: Callable[[pl.DataFrame, dict[str, Any]], T]) -> T | None:
    if not (folder / METRICS).exists():
        return None
    summary = json.loads((folder / SUMMARY).read_text())
    return make(pl.read_parquet(folder / METRICS), summary)


@app.command("publish", help="Upload one pool to the Hub")
def _publish(root: Root) -> None:
    record = RunRecord.read(root)
    commit_to_hub(
        operations(root / "final", experiment_folders(root), prefix=record.prefix),
        record.commit_message,
    )


def experiment_folders(root: Path) -> list[Path]:
    """Return the run's experiment folders that exist: nearest neighbours, places."""
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]
