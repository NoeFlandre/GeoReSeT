"""Commands that rework the published pools from one download, then commit once."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from georeset_common.log import say
from georeset_common.world import land_rings
from huggingface_hub import CommitOperationAdd, HfApi

from georeset_corpus_assessment import harmonise, hub, root_files, settings
from georeset_corpus_assessment.balanced import PAIRS, balanced_scores, write_balanced
from georeset_corpus_assessment.breakdown import (
    read_answers,
)
from georeset_corpus_assessment.cli.files import published_record, read_shapes
from georeset_corpus_assessment.cli.hub_io import (
    commit_to_hub,
    hub_token,
    load_legends,
    snapshot_head,
    uploads_of,
)
from georeset_corpus_assessment.cli.options import Snapshot
from georeset_corpus_assessment.configs import method_tables, tagged_operations
from georeset_corpus_assessment.held_out import held_out_scores, write_held_out
from georeset_corpus_assessment.landscape import (
    landscape,
    photo_scores,
    write_landscape,
)
from georeset_corpus_assessment.layout import (
    KNN_DIR,
    LLM_METRICS,
    LLM_PREDICTIONS,
    METRICS,
    PREDICTIONS,
    SUMMARY,
)
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.publish import redraw_operations
from georeset_corpus_assessment.root_card import (
    ROOT_POOLS,
    SMALL_FILES,
    apply_operations,
    folder_operations,
    publish_root_card,
    refresh_operations,
)
from georeset_corpus_assessment.shared import shared_ids, shared_scores, write_shared

app = typer.Typer()


@app.command("redraw-maps", help="Redraw every published map, in one commit")
def _redraw_maps(
    snapshot: Snapshot,
    shapes: Annotated[
        list[str] | None,
        typer.Option(
            metavar="FOLDER=ROOT", help="The run root whose shapes.parquet holds a folder's polygons"
        ),
    ] = None,
) -> None:  # pragma: no cover
    # One download of the files the maps need, then one commit of every map.
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"*/{LLM_PREDICTIONS}", f"*/{SUMMARY}", f"*/{KNN_DIR}/regions.parquet"],
        local_dir=snapshot,
    )
    roots = dict(pair.split("=", 1) for pair in shapes or [])
    polygons = {folder: read_shapes(Path(root)) for folder, root in roots.items()}
    uploads = redraw_operations(snapshot, land_rings(), polygons)
    say(f"maps {len(uploads)}")
    commit_to_hub(uploads, "Redraw every map in one design, unwrapping the antimeridian")


@app.command(
    "refresh-card",
    help="Redraw the root card's charts, the results table and the folder cards, as a Hub pull request",
)
def _refresh_card(
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    typer.echo(publish_root_card(pr))


@app.command(
    "folder-cards",
    help="Rewrite every pool folder's short card and delete retired files, as one Hub pull request",
)
def _folder_cards(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the small files at the head, one pull request that leaves the root card as it is.
    head = snapshot_head(snapshot, list(SMALL_FILES))
    files = HfApi(token=hub_token()).list_repo_files(
        settings.RESULTS_DATASET, repo_type="dataset", revision=head
    )
    operations = folder_operations(snapshot, files)
    typer.echo(
        commit_to_hub(operations, "Rewrite the folder cards and delete retired files", parent=head, pr=True)
    )


PHOTO_POOLS = tuple(name for name in ROOT_POOLS if "/photos/" in name)


# The published files a landscape run reads from each photo pool.
PHOTO_POOL_FILES = (
    "summary.json",
    LLM_METRICS,
    LLM_PREDICTIONS,
    f"{KNN_DIR}/{PREDICTIONS}",
    f"{KNN_DIR}/{METRICS}",
    f"{KNN_DIR}/regions.parquet",
)


@app.command("landscape", help="Score the photo evals per landscape-score bin and publish, one commit")
def _landscape(
    snapshot: Snapshot, scores: Annotated[Path, typer.Option(help="Local copy of the photo scores")]
) -> None:  # pragma: no cover
    # One download of the photo pools, one of the scores, then one commit.
    head = snapshot_head(
        snapshot,
        [f"{name}/{path}" for name in PHOTO_POOLS for path in PHOTO_POOL_FILES],
    )
    _download_scores(scores)
    pool_ids = pl.concat(
        pl.read_parquet(snapshot / name / LLM_PREDICTIONS, columns=["id"])["id"] for name in PHOTO_POOLS
    )
    photo_scores = _photo_scores(scores, pool_ids.unique())
    written = _write_landscapes(snapshot, photo_scores, load_legends(snapshot))
    commit_to_hub(
        uploads_of(written, snapshot),
        "Score the photo evals per landscape-score bin, per class and to a baseline",
        parent=head,
    )


def _download_scores(folder: Path) -> None:  # pragma: no cover
    """Download the photo dataset's landscape scores once, at the pinned revision."""
    hub.snapshot(
        settings.PHOTO_DATASET,
        ["scores/*"],
        revision=settings.PHOTO_SCORES_REVISION,
        local_dir=folder,
        max_workers=4,
    )


def _write_landscapes(snapshot: Path, scores: pl.DataFrame, legends: dict[str, Legend]) -> list[Path]:
    """Score each photo pool per landscape-score bin and write its tables into it."""
    written: list[Path] = []
    for name in PHOTO_POOLS:
        folder = snapshot / name
        model, knn_answers = read_answers(folder / LLM_PREDICTIONS, folder / KNN_DIR / PREDICTIONS)
        say(f"{name}: {model.height:,} photos")
        legend = legends[published_record(folder).task]
        tables = landscape(model, knn_answers, scores, legend)
        written += write_landscape(folder, tables)
    return written


# The (LFM, Gemma) folders of each eval and kind of sentence.
SENTENCE_PAIRS = tuple(
    (f"{name}", f"{name.removesuffix('/lfm25')}/gemma4")
    for name in ROOT_POOLS
    if "/sentences/" in name and name.endswith("/lfm25")
)


# The published files of a sentence pool that its shared scores are read from.
SHARED_INPUTS = (SUMMARY, LLM_PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}")


@app.command("shared", help="Score LFM and Gemma pools on their shared sentences, one commit")
def _shared(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit.
    head = snapshot_head(
        snapshot,
        [f"*/sentences/*/{path}" for path in SHARED_INPUTS],
    )
    legends = load_legends(snapshot)
    written = [
        path
        for pair in SENTENCE_PAIRS
        for path in _write_shared_pair([snapshot / name for name in pair], legends)
    ]
    commit_to_hub(
        uploads_of(written, snapshot),
        "Score each LFM and Gemma pool on the sentences both samples hold",
        parent=head,
    )


def _write_shared_pair(folders: list[Path], legends: dict[str, Legend]) -> list[Path]:
    """Score both pools of a pair on their shared sentences; write into each."""
    answers = [read_answers(folder / LLM_PREDICTIONS, folder / KNN_DIR / PREDICTIONS) for folder in folders]
    ids = shared_ids(answers[0][0]["id"], answers[1][0]["id"])
    legend = legends[published_record(folders[0]).task]
    say(f"{folders[0].parent}: {ids.len():,} shared sentences")
    return [
        write_shared(folder, shared_scores(model, knn, ids, legend))
        for folder, (model, knn) in zip(folders, answers, strict=True)
    ]


def _photo_scores(folder: Path, ids: pl.Series) -> pl.DataFrame:
    """Return the landscape scores of ``ids`` from the downloaded ``scores/``.

    The scores cover about 80 million photos, so each shard is cut down as it is read.
    """
    return pl.concat(
        photo_scores(pl.read_parquet(path, columns=["platform", "photo_id", "score_landscape"])).filter(
            pl.col("id").is_in(ids.implode())
        )
        for path in sorted((folder / "scores").rglob("*.parquet"))
    )


@app.command("harmonise", help="One-off: move the dataset to the GeoReSeT#273 names (tag v2.0), one commit")
def _harmonise(
    snapshot: Snapshot, out: Annotated[Path, typer.Option(help="Empty folder for the new tree")]
) -> None:  # pragma: no cover
    head = snapshot_head(snapshot, ["*"])
    harmonise.migrate(snapshot, out)
    folders = [*out.glob(f"*/sentences/*/*/{PREDICTIONS}"), *out.glob(f"*/photos/*/{PREDICTIONS}")]
    points = pl.concat([pl.scan_parquet(path).select("lat", "lon") for path in folders])
    root_files.write(out, points, harmonise.VERSION)
    files = [path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()]
    apply_operations(out, refresh_operations(out, files))
    info = HfApi(token=hub_token()).upload_folder(
        repo_id=settings.RESULTS_DATASET,
        repo_type="dataset",
        folder_path=out,
        delete_patterns=["*"],
        commit_message=f"{harmonise.VERSION}: one naming across the GeoReSeT datasets (GeoReSeT#273)",
        parent_commit=head,
    )
    say(info.oid)


@app.command("retag", help="Tag every table of a method other than the language model again, one commit")
def _retag(
    snapshot: Snapshot,
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    # One download of those tables and the summaries, then one commit of the tables tagged again.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    tables = method_tables(api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head))
    hub.snapshot(settings.RESULTS_DATASET, [*tables, f"*/{SUMMARY}"], revision=head, local_dir=snapshot)
    uploads = [CommitOperationAdd(path, str(snapshot / path)) for path in tables]
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads, lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8"))
        ),
        commit_message="Name the model that answers each table: the embedding model for nearest neighbours",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


@app.command("held-out", help="Score the language model on the nearest neighbours' test texts, one commit")
def _held_out(
    snapshot: Snapshot,
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    # One download of both methods' answers, then one commit of a table per pool.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    patterns = [f"*/{path}" for path in SHARED_INPUTS]
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    legends = load_legends(snapshot)
    written: list[Path] = []
    for name in ROOT_POOLS:
        folder = snapshot / name
        model, knn = read_answers(folder / LLM_PREDICTIONS, folder / KNN_DIR / PREDICTIONS)
        if knn is not None:
            legend = legends[published_record(folder).task]
            written.append(write_held_out(folder, held_out_scores(model, knn, legend)))
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads_of(written, snapshot),
            lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8")),
        ),
        commit_message="Score the language model on the nearest neighbours' test texts alone",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


# The labellers whose sentence pools come in pairs.
LABELLERS = ("lfm25", "gemma4")


@app.command(
    "balanced", help="Score each pair of sentence pools on the cells both hold, at one class mix, one commit"
)
def _balanced(
    snapshot: Snapshot,
    pr: Annotated[
        str | None, typer.Option(help="Add to this open Hub pull request (refs/pr/N) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit of a table per pool.
    api = HfApi(token=hub_token())
    target = pr or "main"
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    patterns = [f"*/sentences/*/*/{path}" for path in (SUMMARY, LLM_PREDICTIONS)]
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    legends = load_legends(snapshot)
    written = [
        path
        for task, labeller, pair in product(legends, LABELLERS, PAIRS)
        for path in _write_balanced_pair(snapshot / task / "sentences", pair, labeller, legends[task])
    ]
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(
            uploads_of(written, snapshot),
            lambda where: json.loads((snapshot / where / SUMMARY).read_text(encoding="utf-8")),
        ),
        commit_message="Score each pair of sentence pools on the cells both hold, at one class mix",
        parent_commit=head,
        revision=target,
    )
    say(info.oid)


def _write_balanced_pair(
    sentences: Path, pair: tuple[str, str], labeller: str, legend: Legend
) -> list[Path]:  # pragma: no cover
    """Score the pools ``pair`` under ``sentences`` on the cells both hold, at one mix; write each."""
    folders = [sentences / kind / labeller for kind in pair]
    columns = ["cell", "gold_identifiers", "predicted"]
    first, second = (pl.read_parquet(folder / LLM_PREDICTIONS, columns=columns) for folder in folders)
    scores = balanced_scores(first, second, legend)
    return [write_balanced(folder, table) for folder, table in zip(folders, scores, strict=True)]
