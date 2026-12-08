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
- ``quality score``: sample one dataset and score it with GlotLID (CPU job).
- ``quality report``: summary table and boxplots of the scores (CPU job).

``georeset-assess --help`` lists the commands, and ``<command> --help`` their options.
Exit codes: 0 the command finished; 1 it failed (the traceback is in the job log);
2 a usage error, such as an unknown command, a missing option or a value out of its
choices.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import polars as pl
import typer
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
)
from huggingface_hub.errors import HfHubHTTPError

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.ablation_card import (
    FILTERS_DIR,
    filters_configs,
    filters_section,
    read_pool_filters,
)
from georeset_corpus_assessment.ablation_card import POOLS as FILTER_POOLS
from georeset_corpus_assessment.ablation_card import RERUN as FILTERS_RERUN
from georeset_corpus_assessment.ablation_hub import KNN_METRICS, RESCORE_INPUTS, read_flags, rescore_pool
from georeset_corpus_assessment.ablation_knn import rerun
from georeset_corpus_assessment.breakdown import (
    breakdown,
    photo_sources,
    read_answers,
    read_breakdown,
    write_breakdown,
)
from georeset_corpus_assessment.card import LANGUAGES, KnnResults, PlaceResults
from georeset_corpus_assessment.comparison import Variant, best_k, render_comparison
from georeset_corpus_assessment.control import Setup, cycle
from georeset_corpus_assessment.controller import dump_memory, load_memory
from georeset_corpus_assessment.engine import max_num_seqs
from georeset_corpus_assessment.g5k import CommandError, Grid, home_relative
from georeset_corpus_assessment.hub import SERVER_ERRORS, with_backoff
from georeset_corpus_assessment.knn import (
    TEST_SHARE,
    VECTOR_FOLDERS,
    Sets,
    build_sets,
    choose_test_area,
    fill_by_text,
    read_vectors,
    run_knn,
    score_languages,
    text_keys,
    vectors_by_key,
    with_parent,
)
from georeset_corpus_assessment.landscape import (
    landscape,
    photo_scores,
    write_landscape,
)
from georeset_corpus_assessment.landscape_examples import (
    EXAMPLE_SHARDS,
    pick_examples,
    render_examples,
    tenth_ranges,
)
from georeset_corpus_assessment.landscape_figure import render_landscape_figures
from georeset_corpus_assessment.legend import Legend, load_legend
from georeset_corpus_assessment.location import (
    compare_pools,
    location_configs,
    location_inputs,
    location_section,
    run_located,
    sphere_vectors,
)
from georeset_corpus_assessment.photos import (
    CAPTIONERS,
    captions_of,
    eligible_pool,
    for_captioner,
    gold_codes_of,
    keyed_photos,
    labelled_head,
    paired_photos,
    sampled_order,
    stored_index,
    texts_of,
)
from georeset_corpus_assessment.pipeline import RunConfig
from georeset_corpus_assessment.places import run_places
from georeset_corpus_assessment.pool import (
    NLLB,
    ORIGINAL,
    add_cells,
    attach_gold,
    landuse_ids,
    select_sentences,
)
from georeset_corpus_assessment.prepare import (
    DECISION_COLUMNS,
    LABEL_COLUMNS,
    SENTENCE_COLUMNS,
    TRANSLATION_COLUMNS,
    build_pool,
    compact_labels,
    legend_table_from_csv,
    select_part,
)
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PLACES_DIR,
    POLYGON_MAP,
    PREDICTIONS,
    CardInputs,
    comparison_operations,
    finalize,
    legacy_deletions,
    operations,
    photo_folder,
    redraw_operations,
    sentences_folder,
    worldcover_folder,
)
from georeset_corpus_assessment.quality_hub import (
    DATASETS,
    publish_quality_card,
    report_scores,
    score_dataset,
)
from georeset_corpus_assessment.record import RECORD_FILE, RunRecord, write_record
from georeset_corpus_assessment.root_card import (
    ROOT_POOLS,
    hub_variant,
    publish_root_card,
)
from georeset_corpus_assessment.sampling import matched_order, round_robin
from georeset_corpus_assessment.scoring import Summary, top_languages
from georeset_corpus_assessment.search import GpuNearest
from georeset_corpus_assessment.shared import shared_ids, shared_scores, write_shared
from georeset_corpus_assessment.translated_card import (
    configs,
    splice,
    translation_section,
)
from georeset_corpus_assessment.worker import Limits, WorkerJob, claim_count, work
from georeset_corpus_assessment.worldcover import (
    label_points,
    label_wkb,
    tile_corner,
    tile_keys,
    tile_url,
    vrt,
)
from georeset_corpus_assessment.worldcover import legend_table as worldcover_legend
from georeset_corpus_assessment.worldcover import with_gold as with_worldcover_gold
from georeset_corpus_assessment.worldmap import load_land

if TYPE_CHECKING:
    from collections.abc import Callable

CYCLE_SECONDS = 60
SHAPES_FILE = "shapes.parquet"
# Each sentence's corpus source, looked up once per run root.
SOURCES_FILE = "sources.parquet"
POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]
STOP_BEFORE_END_MINUTES = 20
IDLE_MINUTES = 10


app = typer.Typer(
    help="Evaluate the GeoReSeT corpus and photo captions against land-cover maps, one step per command.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # job logs keep the plain traceback
    rich_markup_mode=None,
)
quality = typer.Typer(help="Text quality audit", no_args_is_help=True)
app.add_typer(quality, name="quality")


def main() -> None:
    """Run the command line: ``georeset-assess <command> [options]``."""
    app(prog_name="georeset-assess")


def _one_of(choices: tuple[str, ...]) -> Callable[[str], str]:
    """A parser that accepts only ``choices``: a usage error (exit 2) names them otherwise."""

    def parse(value: str) -> str:
        if value not in choices:
            raise typer.BadParameter(f"{value!r} is not one of {', '.join(choices)}")
        return value

    return parse


def _choice(choices: tuple[str, ...], *flags: str, help_text: str | None = None) -> typer.models.OptionInfo:
    return typer.Option(*flags, parser=_one_of(choices), metavar="|".join(choices), help=help_text)


ROUNDS = tuple(settings.LABELLING_ROUNDS)
TASKS = ("eunis", "worldcover")
Root = Annotated[Path, typer.Option(help="The run root")]
Folder = Annotated[Path, typer.Option()]
Workers = Annotated[int, typer.Option()]
Round = Annotated[str, _choice(ROUNDS, "--round")]
Snapshot = Annotated[Path, typer.Option(help="Local copy of the published files")]
Pending = Annotated[list[str] | None, typer.Option(help="A run still to come; repeat for each")]


@quality.command("score", help="Score one sample")
def _quality_score(dataset: Annotated[str, _choice(DATASETS)], out: Folder) -> None:  # pragma: no cover
    score_dataset(dataset, out)


@quality.command("report", help="Summary and boxplots")
def _quality_report(scores: Folder, out: Folder) -> None:  # pragma: no cover
    report_scores(scores, out)


@quality.command("card", help="Add the audit to the live root card, with its figures")
def _quality_card(report: Folder) -> None:  # pragma: no cover
    publish_quality_card(report)


def _source_files(
    prefix: str, revision: str = settings.SOURCE_DATASET_REVISION
) -> list[str]:  # pragma: no cover
    files = HfApi().list_repo_files(settings.SOURCE_DATASET, repo_type="dataset", revision=revision)
    return [name for name in files if name.startswith(prefix) and name.endswith(".parquet")]


# Hub reads are paced: a pause before each file, and back-off on HTTP 429.
HUB_PAUSE_S = 2.0


def _hub_file(name: str, revision: str) -> str:  # pragma: no cover
    """Download one file of the source dataset, paced and retried on HTTP 429."""
    time.sleep(HUB_PAUSE_S)
    return str(hub.download(settings.SOURCE_DATASET, name, revision=revision))


def _read_source(
    names: list[str],
    columns: list[str],
    revision: str = settings.SOURCE_DATASET_REVISION,
) -> pl.DataFrame:  # pragma: no cover
    paths = [_hub_file(name, revision) for name in names]
    table = pl.read_parquet(paths, columns=columns)
    for path in paths:
        Path(path).resolve().unlink()
    return table


def _kept_rows(name: str, revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:  # pragma: no cover
    """Return the wanted rows of one source file; only those are read into memory."""
    path = _hub_file(name, revision)
    rows = pl.scan_parquet(path).filter(pl.col(key).is_in(wanted.implode())).collect()
    Path(path).resolve().unlink()
    return rows


@app.command("prepare-worldcover", help="WorldCover pool")
def _prepare_worldcover(
    root: Root,
    round_: Round,
    parts: Workers = 16,
    workers: Workers = 16,
    oversample: Workers = 140_000,
    landuse: Annotated[str, _choice(settings.LANDUSE_CHOICES)] = "yes",
) -> None:  # pragma: no cover
    decisions = _read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    files = _source_files("data/")
    pool = pl.concat(
        [
            add_cells(
                select_sentences(
                    _read_source(select_part(files, part, parts), SENTENCE_COLUMNS),
                    relevant,
                )
            )
            for part in range(parts)
        ],
        how="vertical",
    )
    shapes = _read_source(_source_files("polygons/shapes/"), ["polygon_id", "geometry"])
    order = _worldcover_order(
        round_robin(pool, settings.SEED).head(oversample),
        shapes,
        root,
        workers,
    )
    order.write_parquet(root / "order.parquet")
    pool.select("id", "text", "cell", "polygon_id").write_parquet(root / "pool.parquet")
    worldcover_legend().write_parquet(root / "legend.parquet")
    record = {
        "landuse": landuse,
        "round": round_,
        "task": "worldcover",
        "folder": worldcover_folder(landuse, round_),
    }
    write_record(root, record)
    print(f"pool {pool.height:,}, order {order.height:,}")  # noqa: T201


def _worldcover_order(
    head: pl.DataFrame, shapes: pl.DataFrame, root: Path, workers: int
) -> pl.DataFrame:  # pragma: no cover
    """Label the polygons of an ordered head and keep the first sentences with gold."""
    head = head.join(shapes, on="polygon_id", how="inner").sort("position")
    labels = label_wkb(head["geometry"].to_list(), _write_worldcover_vrt(root), workers)
    return with_worldcover_gold(head.drop("geometry"), labels, settings.LIMIT)


def _local(source: Path, pattern: str, columns: list[str]) -> pl.LazyFrame:  # pragma: no cover
    """Scan the given columns of a local copy of the corpus (no Hub reads)."""
    return pl.scan_parquet(source / pattern).select(columns)


@app.command("prepare-translated", help="Translated pool and its matched English pool")
def _prepare_translated(
    source: Folder,
    round_: Round,
    task: Annotated[str, _choice(TASKS)],
    translated: Folder,
    matched: Folder,
    workers: Workers = 16,
    oversample: Workers = 140_000,
) -> None:  # pragma: no cover
    """Write the translated run's root and the matched English run's root.

    Both read one local copy of the corpus at the pinned revision (``--source``),
    so the sentences are read once for both. The matched English sample takes
    the cells of the translated sample, with the same sampler and seed.
    """
    decisions = _local(source, settings.LABELLING_ROUNDS[round_], DECISION_COLUMNS)
    landuse = landuse_ids(decisions.collect(), "yes")
    columns = [*SENTENCE_COLUMNS, *TRANSLATION_COLUMNS]
    sentences = (
        _local(source, "data/*/*/*.parquet", columns).filter(pl.col("polygon_ids").list.len() == 1).collect()
    )
    pools = {kind: select_sentences(sentences, landuse, kind) for kind in (NLLB, ORIGINAL)}
    run = Translation(source, round_, task, translated, matched, workers, oversample)
    prepare = _eunis_runs if task == "eunis" else _worldcover_runs
    pools, orders, legend = prepare(run, pools)
    roots = {NLLB: (translated, "translated"), ORIGINAL: (matched, "matched")}
    for kind, (root, sentences_kind) in roots.items():
        _write_run(root, orders[kind], legend, run, sentences_kind)
        _write_pool(root, pools[kind], keep=task == "eunis")


@dataclass(frozen=True)
class Translation:
    """The options of ``prepare-translated``, shared by the steps that build its two runs."""

    source: Path  # a local copy of the corpus at the pinned revision
    labelling_round: str
    task: str
    translated: Path  # the translated run's root
    matched: Path  # the matched English run's root
    workers: int
    oversample: int


Runs = tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame], pl.DataFrame]


def _eunis_runs(run: Translation, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools with gold, both orders and the EUNIS legend."""
    labels = _local(run.source, "polygons/eunis/*.parquet", LABEL_COLUMNS)
    labels = compact_labels(labels.collect())
    pools = {kind: add_cells(attach_gold(pool, labels)) for kind, pool in pools.items()}
    translated = round_robin(pools[NLLB], settings.SEED).head(settings.LIMIT)
    matched = matched_order(pools[ORIGINAL], translated, settings.SEED)
    orders = {NLLB: translated, ORIGINAL: matched.head(settings.LIMIT)}
    return pools, orders, _eunis_legend(run.translated)


def _worldcover_runs(run: Translation, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools, both orders labelled with WorldCover, and its legend."""
    pools = {kind: add_cells(pool) for kind, pool in pools.items()}
    shapes = _local(run.source, "polygons/shapes/*.parquet", ["polygon_id", "geometry"]).collect()
    head = round_robin(pools[NLLB], settings.SEED).head(run.oversample)
    translated = _worldcover_order(head, shapes, run.translated, run.workers)
    head = matched_order(pools[ORIGINAL], translated, settings.SEED)
    matched = _worldcover_order(head.head(run.oversample), shapes, run.matched, run.workers)
    return pools, {NLLB: translated, ORIGINAL: matched}, worldcover_legend()


def _write_run(
    root: Path,
    order: pl.DataFrame,
    legend: pl.DataFrame,
    run: Translation,
    sentences: str,
) -> None:  # pragma: no cover
    """Write one run's order, legend and record."""
    root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(root / "order.parquet")
    legend.write_parquet(root / "legend.parquet")
    record = {
        "landuse": "yes",
        "round": run.labelling_round,
        "task": run.task,
        "sentences": sentences,
        "folder": sentences_folder(run.task, sentences, run.labelling_round),
    }
    write_record(root, record)
    print(f"{sentences}: order {order.height:,}")  # noqa: T201


def _write_pool(root: Path, pool: pl.DataFrame, *, keep: bool) -> None:  # pragma: no cover
    """Record the pool's size, and keep the pool itself when its gold is known.

    A WorldCover pool has gold only in its sample, so only its size is kept.
    """
    if keep:
        pool.select(*POOL_COLUMNS).write_parquet(root / "pool.parquet")
    written = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
    write_record(root, {**written, "pool": pool.height})
    print(f"{written['sentences']}: pool {pool.height:,}")  # noqa: T201


def _eunis_legend(folder: Path) -> pl.DataFrame:  # pragma: no cover
    """Download the detailed EUNIS legend and return its hierarchy table."""
    folder.mkdir(parents=True, exist_ok=True)
    legend_csv = folder / "eunis_legend_detailed.csv"
    with_backoff(
        lambda: urllib.request.urlretrieve(settings.LEGEND_URL, legend_csv),  # noqa: S310
        statuses=SERVER_ERRORS,
    )
    table = legend_table_from_csv(legend_csv)
    legend_csv.unlink()
    return table


@app.command("prepare", help="Build the order and legend")
def _prepare(
    root: Root,
    parts: Workers = 16,
    landuse: Annotated[str, _choice(settings.LANDUSE_CHOICES)] = "yes",
    round_: Annotated[
        str,
        _choice(
            ROUNDS, "--round", help_text="The labelling round whose land-use decisions pick the sentences"
        ),
    ] = settings.DEFAULT_ROUND,
) -> None:  # pragma: no cover
    labels = _read_source(_source_files("polygons/eunis/"), LABEL_COLUMNS)
    decisions = _read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    sentence_files = _source_files("data/")
    pools = [
        build_pool(
            _read_source(select_part(sentence_files, part, parts), SENTENCE_COLUMNS),
            labels,
            relevant,
        )
        for part in range(parts)
    ]
    pool = pl.concat(pools, how="vertical")
    order = round_robin(pool, settings.SEED).head(settings.LIMIT)
    root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(root / "order.parquet")
    pool.select(POOL_COLUMNS).write_parquet(root / "pool.parquet")
    write_record(root, {"landuse": landuse, "round": round_})
    _eunis_legend(root).write_parquet(root / "legend.parquet")
    print(f"pool {pool.height:,} sentences, order {order.height:,} rows")  # noqa: T201


def _write_worldcover_vrt(folder: Path) -> Path:  # pragma: no cover
    """Write the VRT over ESA's public WorldCover tiles into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    raster = folder / "worldcover.vrt"
    raster.write_text(
        vrt([(*tile_corner(key), tile_url(key)) for key in tile_keys()]),
        encoding="utf-8",
    )
    return raster


@app.command("prepare-photos-worldcover", help="Build the WorldCover photo pool and order")
def _prepare_photos_worldcover(
    compact: Folder, index: Folder, out: Folder, workers: Workers = 16, oversample: Workers = 130_000
) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(index),
        captions_of(compact, "gemma"),
        captions_of(compact, "lfm"),
    )
    head = round_robin(keyed_photos(photos), settings.SEED).head(oversample)
    raster = _write_worldcover_vrt(out)
    codes = label_points(head["lon"].to_list(), head["lat"].to_list(), raster, workers)
    labelled = labelled_head(head, codes, len(codes))
    pool = labelled.select("id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon")
    order = labelled.head(settings.LIMIT).join(texts_of(photos), on="id", how="left")
    pool.write_parquet(out / "pool.parquet")
    order.write_parquet(out / "order.parquet")
    sizes = f"paired {photos.height:,}, labelled {pool.height:,}, order {order.height:,}"
    print(sizes)  # noqa: T201


@app.command("prepare-photos", help="Build the photo pool and order")
def _prepare_photos(compact: Folder, index: Folder, raster: Folder, out: Folder) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(index),
        captions_of(compact, "gemma"),
        captions_of(compact, "lfm"),
    )
    photos = gold_codes_of(photos, raster)
    pool = eligible_pool(photos)
    order = sampled_order(pool, texts_of(photos), settings.SEED, settings.LIMIT)
    out.mkdir(parents=True, exist_ok=True)
    pool.write_parquet(out / "pool.parquet")
    order.write_parquet(out / "order.parquet")
    print(f"eligible {pool.height:,} photos, order {order.height:,}")  # noqa: T201


@app.command("photo-root", help="Set up one captioner's run")
def _photo_root(
    prepared: Folder,
    root: Root,
    captioner: Annotated[str, _choice(tuple(sorted(CAPTIONERS)))],
    legend: Annotated[Path | None, typer.Option()] = None,
    task: Annotated[str, _choice(TASKS)] = "eunis",
    revision: Annotated[str, typer.Option()] = settings.PHOTO_DATASET_REVISION,
) -> None:  # pragma: no cover
    if task == "eunis" and legend is None:
        raise typer.BadParameter("the EUNIS task needs --legend")
    root.mkdir(parents=True, exist_ok=True)
    order = pl.read_parquet(prepared / "order.parquet")
    for_captioner(order, captioner).write_parquet(root / "order.parquet")
    pl.read_parquet(prepared / "pool.parquet").write_parquet(root / "pool.parquet")
    if task == "worldcover" or legend is None:
        worldcover_legend().write_parquet(root / "legend.parquet")
    else:
        shutil.copyfile(legend, root / "legend.parquet")
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": captioner,
        "task": task,
        "folder": photo_folder(captioner, task),
        "source_revision": revision,
    }
    write_record(root, record)


@app.command("work", help="Answer queued items on one GPU")
def _work(
    root: Root,
    job: Annotated[str, typer.Option()],
    model_dir: Folder,
    walltime_minutes: Workers,
    memory_mib: Workers,
    gpu: Annotated[str, typer.Option()],
) -> None:  # pragma: no cover
    from georeset_corpus_assessment.engine import VllmEngine  # noqa: PLC0415

    started = time.monotonic()
    record = RunRecord.read(root)
    engine = VllmEngine(model_dir, memory_mib)
    worker = WorkerJob(
        order=pl.read_parquet(root / "order.parquet"),
        legend=load_legend(pl.read_parquet(root / "legend.parquet")),
        engine=engine,
        root=root,
        job_id=job,
        config=RunConfig(
            model_id=settings.MODEL_ID,
            model_revision=settings.MODEL_REVISION,
            dataset_revision=record.dataset_revision,
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=gpu,
            task=record.task,
        ),
        item_size=settings.ITEM_SIZE,
    )
    limits = Limits(
        deadline=started + (walltime_minutes - STOP_BEFORE_END_MINUTES) * 60,
        idle_seconds=IDLE_MINUTES * 60,
        claim_count=claim_count(max_num_seqs(memory_mib), settings.ITEM_SIZE),
    )
    finished = work(worker, limits, time.monotonic, time.sleep, _now)
    print(f"finished items: {finished}")  # noqa: T201


def _now() -> str:  # pragma: no cover
    return datetime.now(tz=UTC).isoformat()


def _run(command: list[str]) -> str:  # pragma: no cover
    try:
        result = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, check=True, timeout=300
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise CommandError(str(error)) from error
    return result.stdout


@app.command("control", help="Run the controller loop")
def _control(
    root: Root,
    hours: Annotated[float, typer.Option()],
    publish: Annotated[
        bool, typer.Option(help="Publish when every item is in; else only score (COLLECTED)")
    ] = True,
) -> None:  # pragma: no cover
    setup = Setup(
        items=settings.LIMIT // settings.ITEM_SIZE,
        item_size=settings.ITEM_SIZE,
        results=root / "results",
        clusters=settings.CLUSTERS,
    )
    setup.results.mkdir(parents=True, exist_ok=True)
    grid = Grid(run=_run, root=home_relative(root, Path.home()))
    memory_file = root / "controller.json"
    stop_at = time.monotonic() + hours * 3600
    while time.monotonic() < stop_at:
        memory = load_memory(memory_file.read_text() if memory_file.exists() else "")
        report = cycle(grid, setup, memory, datetime.now().astimezone())
        _write_atomic(memory_file, dump_memory(memory))
        _write_atomic(root / "status.json", json.dumps(report, indent=1))
        if report["finished"]:
            _finish(root, publish=publish)
            return
        time.sleep(CYCLE_SECONDS)


def _finish(root: Path, *, publish: bool) -> None:  # pragma: no cover
    """Score the collected run, publish it unless held, and mark the root."""
    _finalize(root)
    if publish:
        _publish(root)
    (root / ("PUBLISHED" if publish else "COLLECTED")).touch()


def _write_atomic(path: Path, text: str) -> None:  # pragma: no cover
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _knn_pool(root: Path, columns: list[str] | None = None) -> pl.DataFrame:
    """Return the run's neighbour pool: its ``pool.parquet``, else its sample.

    The WorldCover sentence runs label only their sample, so it is their pool.
    """
    path = root / "pool.parquet"
    return pl.read_parquet(path if path.exists() else root / "order.parquet", columns=columns)


@app.command("knn-vectors", help="Keep the pool's vectors")
def _knn_vectors(root: Root) -> None:  # pragma: no cover
    """Keep the corpus vectors of the pool's texts, from one copy of their folder."""
    pool = _knn_pool(root, ["id", "text"])
    sentences = RunRecord.read(root).sentences
    folder, key = VECTOR_FOLDERS.get(sentences, VECTOR_FOLDERS["original"])
    local = hub.snapshot(
        settings.SOURCE_DATASET, [f"{folder}/*.parquet"], revision=settings.EMBEDDINGS_REVISION
    )
    keys = text_keys(pool)
    stored = (
        pl.scan_parquet(Path(local) / folder / "*.parquet")
        .select(pl.col(key).alias("key"), "vector")
        .filter(pl.col("key").is_in(keys["key"].unique().implode()))
        .collect()
    )
    vectors = vectors_by_key(keys, stored)
    fill_by_text(pool, vectors).write_parquet(root / "vectors.parquet")


def _shapes(root: Path) -> list:  # pragma: no cover
    """Return the polygons of the sample, when ``sample-shapes`` has kept them."""
    path = root / SHAPES_FILE
    if not path.exists():
        return []
    import shapely  # noqa: PLC0415

    return list(shapely.from_wkb(pl.read_parquet(path)["geometry"].to_list()))


@app.command("sample-shapes", help="Keep the polygons of the sample, for its map (CPU)")
def _sample_shapes(root: Root) -> None:  # pragma: no cover
    wanted = pl.read_parquet(root / "order.parquet")["polygon_id"].unique()
    kept = [
        _kept_rows(name, settings.SOURCE_DATASET_REVISION, "polygon_id", wanted)
        for name in _source_files("polygons/shapes/")
    ]
    shapes = pl.concat(kept).select("polygon_id", "geometry")
    shapes.write_parquet(root / SHAPES_FILE)
    print(f"shapes {shapes.height:,} of {wanted.len():,} polygons")  # noqa: T201


@app.command("knn-embed", help="Embed the pool sentences with no stored vector (GPU)")
def _knn_embed(
    root: Root,
    model_dir: Folder,
    # Photo captions are embedded up to 4,096 tokens, as in the photo dataset.
    max_tokens: Workers = 512,
) -> None:  # pragma: no cover
    from georeset_corpus_assessment.embedding import (  # noqa: PLC0415
        VllmEncoder,
        embed_missing,
    )

    pool = _knn_pool(root, ["id", "text"])
    stored = root / "vectors.parquet"
    vectors = pl.read_parquet(stored) if stored.exists() else pl.DataFrame(schema={"id": pl.String})
    filled, record = embed_missing(pool, vectors, VllmEncoder(model_dir, max_tokens))
    temporary = stored.with_suffix(".tmp.parquet")
    filled.write_parquet(temporary)
    temporary.replace(stored)
    _write_atomic(root / "embedded.json", json.dumps(record, indent=1))
    print(record)  # noqa: T201


def _sets(root: Path, legend: Legend, *, located: bool = False) -> Sets:  # pragma: no cover
    """Return the root's split; ``located``: each text's vector is its place, not its words."""
    pool = _knn_pool(root)
    parents = with_parent(pool)["parent"].to_list()
    return build_sets(
        pool,
        pl.read_parquet(root / "order.parquet"),
        sphere_vectors(pool) if located else read_vectors(root),
        legend=legend,
        area=choose_test_area(parents, settings.SEED, TEST_SHARE),
        by_text=not located,
    )


def _write(folder: Path, tables: dict[str, pl.DataFrame], summary: dict) -> None:  # pragma: no cover
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, tables["metrics"], sep="\n")  # noqa: T201


@app.command("knn", help="Run the KNN evaluation on one GPU")
def _knn(root: Root) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    sets = _sets(root, legend)
    report = run_knn(sets, legend=legend, nearest=GpuNearest())
    tables = {
        "predictions": report.predictions,
        "neighbours": report.neighbours,
        "metrics": report.metrics,
        "regions": sets.regions,
    }
    if "language" in sets.test.columns:
        order = pl.read_parquet(root / "order.parquet", columns=["language"])
        languages = top_languages(order)
        tables["languages"] = score_languages(report.predictions, sets.test, legend, languages)
    _write(root / KNN_DIR, tables, sets.summary)


@app.command("knn-places", help="Run the per-place KNN on one GPU")
def _knn_places(root: Root) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    report = run_places(_sets(root, legend), legend=legend, nearest=GpuNearest())
    tables = {"predictions": report.predictions, "metrics": report.metrics}
    _write(root / PLACES_DIR, tables, report.summary)


@app.command("knn-geo", help="Run and publish the location-only nearest neighbours of one root (CPU)")
def _knn_geo(
    root: Root,
    pool: Annotated[
        str, _choice(ROOT_POOLS, "--pool", help_text="The pool folder the root's run was published as")
    ],
) -> None:  # pragma: no cover
    # The pool is named, not read from the root: early roots record folder names of an earlier layout.
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    # Photos are their own places: only sentence pools have a place test.
    written = run_located(_sets(root, legend, located=True), legend, root, places="/sentences/" in pool)
    # Each root commits its own folders, so jobs on several roots do not conflict.
    uploads = [
        CommitOperationAdd(f"{pool}/{path.relative_to(root).as_posix()}", str(path)) for path in written
    ]
    _commit(uploads, f"Location-only nearest neighbours of {pool}")


@app.command(
    "location-card", help="Compare the location-only baseline with the text and add it to the root card"
)
def _location_card(snapshot: Snapshot) -> None:  # pragma: no cover
    head = _snapshot(snapshot, location_inputs(ROOT_POOLS))
    pools, written = compare_pools(snapshot, ROOT_POOLS, _legends(snapshot))
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    card = splice(readme, location_section(pools), location_configs(pools))
    _commit(
        [*_uploads(written, snapshot), *comparison_operations(card)],
        "Add the location-only baseline and its gaps to the root card",
        parent=head,
    )


@app.command("fetch", help="Download the published results")
def _fetch(root: Root) -> None:  # pragma: no cover
    # The published answers become the one result item that finalize reads.
    path = f"{RunRecord.read(root).prefix}{PREDICTIONS}"
    hub.snapshot(settings.RESULTS_DATASET, [path], local_dir=root / "published")
    (root / "results").mkdir(exist_ok=True)
    (root / "published" / path).rename(root / "results" / "item-00000.parquet")


@app.command("finalize", help="Score and write the card")
def _finalize(root: Root) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    record = RunRecord.read(root)
    pool = record.pool or _knn_pool(root, ["id"]).height
    knn, places = _knn_and_places(root)
    order = pl.read_parquet(root / "order.parquet")
    sources = order.select("id", "source_text", "language") if "language" in order.columns else None
    inputs = CardInputs(
        legend,
        load_land(),
        pool,
        landuse=record.landuse,
        knn=knn,
        places=places,
        labelling_round=record.labelling_round,
        unit=record.unit,
        captioner=record.captioner,
        source_revision=record.dataset_revision,
        task=record.task,
        shapes=_shapes(root),
        sentences=record.sentences,
        sources=sources,
    )
    final = root / "final"
    metrics = finalize(root / "results", final, inputs)
    model, knn_answers = read_answers(final / PREDICTIONS, root / KNN_DIR / PREDICTIONS)
    sources = _sources(root, record, model["id"])
    write_breakdown(final, breakdown(model, knn_answers, sources, legend))
    print(metrics)  # noqa: T201


def _sources(root: Path, record: RunRecord, ids: pl.Series) -> pl.DataFrame:  # pragma: no cover
    """Return each text's source: a photo's platform, or a sentence's corpus source.

    Sentence sources are read from the corpus once and kept in the run root.
    """
    if record.unit == "photo":
        return photo_sources(ids)
    path = root / SOURCES_FILE
    if not path.exists():
        _corpus_sources(ids, record.dataset_revision).write_parquet(path)
    return pl.read_parquet(path)


def _corpus_sources(ids: pl.Series, revision: str) -> pl.DataFrame:  # pragma: no cover
    """Look up the corpus source of each sentence id, one corpus file at a time."""
    return pl.concat(
        _kept_rows(name, revision, "id", ids).select("id", "source")
        for name in _source_files("data/", revision)
    )


def _knn_and_places(
    root: Path,
) -> tuple[KnnResults | None, PlaceResults | None]:  # pragma: no cover
    knn, places = root / KNN_DIR, root / PLACES_DIR
    return (
        _read(knn, lambda m, s: KnnResults(m, s, pl.read_parquet(knn / "regions.parquet"))),
        _read(places, PlaceResults),
    )


def _variant(root: Path) -> Variant:  # pragma: no cover
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
    run = RunRecord.read(root)
    knn, places = _knn_and_places(root)
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(root / "final" / "metrics.parquet"),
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
    runs = [_variant(root) for root in roots]
    english_runs = _published_runs(english, snapshot)
    section = translation_section([*runs, *english_runs], _languages_of(roots))
    if not any(_splice_card(section, runs) for _ in range(CARD_ATTEMPTS)):
        message = "the card kept moving; nothing was committed"
        raise RuntimeError(message)


def _languages_of(roots: list[Path]) -> dict[str, pl.DataFrame]:  # pragma: no cover
    """Return the runs' scores per source language, by Hub folder, where kept."""
    found = {}
    for root in roots:
        path = root / "final" / LANGUAGES
        if path.exists():
            found[RunRecord.read(root).prefix.rstrip("/")] = pl.read_parquet(path)
    return found


CARD_ATTEMPTS = 5


def _published_runs(folders: list[str], snapshot: Path) -> list[Variant]:  # pragma: no cover
    """Read published runs' card inputs from one download of their score files."""
    names = (
        "summary.json",
        "metrics.parquet",
        "*/metrics.parquet",
        "knn/regions.parquet",
    )
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"{folder}/{name}" for folder in folders for name in names],
        local_dir=snapshot,
    )
    return [hub_variant(snapshot / folder, folder) for folder in folders]


def _splice_card(section: str, runs: list[Variant]) -> bool:  # pragma: no cover
    """Commit the spliced card on the current head; False when the card moved."""
    api = HfApi(token=_token())
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    paths = set(api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head))
    readme = hub.download(settings.RESULTS_DATASET, "README.md", revision=head)
    card = splice(readme.read_text(encoding="utf-8"), section, configs(runs, paths))
    try:
        api.create_commit(
            settings.RESULTS_DATASET,
            repo_type="dataset",
            operations=[CommitOperationAdd("README.md", card.encode("utf-8"))],
            commit_message="Root card: the translated sentences section",
            parent_commit=head,
        )
    except HfHubHTTPError as error:
        print(f"card moved, retrying: {error}")  # noqa: T201
        return False
    return True


def _read[T](folder: Path, make: Callable[[pl.DataFrame, dict], T]) -> T | None:  # pragma: no cover
    if not (folder / "metrics.parquet").exists():
        return None
    summary = json.loads((folder / "summary.json").read_text())
    return make(pl.read_parquet(folder / "metrics.parquet"), summary)


@app.command("publish", help="Upload one pool to the Hub")
def _publish(root: Root) -> None:  # pragma: no cover
    record = RunRecord.read(root)
    _commit(
        operations(root / "final", _experiment_folders(root), prefix=record.prefix),
        record.commit_message,
    )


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
        [f"*/{PREDICTIONS}", "*/summary.json", "*/knn/regions.parquet"],
        local_dir=snapshot,
    )
    roots = dict(pair.split("=", 1) for pair in shapes or [])
    polygons = {folder: _shapes(Path(root)) for folder, root in roots.items()}
    uploads = redraw_operations(snapshot, load_land(), polygons)
    print(f"maps {len(uploads)}")  # noqa: T201
    _commit(uploads, "Redraw every map in one design, unwrapping the antimeridian")


@app.command("refresh-card", help="Rebuild the root card from the published pools, one commit")
def _refresh_card(pending: Pending = None) -> None:  # pragma: no cover
    print(publish_root_card(pending or []))  # noqa: T201


PHOTO_POOLS = tuple(name for name in ROOT_POOLS if "/photos/" in name)
# The published files a landscape run reads from each photo pool.
PHOTO_POOL_FILES = (
    "summary.json",
    "metrics.parquet",
    PREDICTIONS,
    f"{KNN_DIR}/{PREDICTIONS}",
    f"{KNN_DIR}/metrics.parquet",
    f"{KNN_DIR}/regions.parquet",
)


@app.command("landscape", help="Score the photo evals per landscape-score bin and publish, one commit")
def _landscape(
    snapshot: Snapshot, scores: Annotated[Path, typer.Option(help="Local copy of the photo scores")]
) -> None:  # pragma: no cover
    # One download of the photo pools, one of the scores and example shards, then
    # one commit.
    head = _snapshot(
        snapshot,
        [f"{name}/{path}" for name in PHOTO_POOLS for path in PHOTO_POOL_FILES],
    )
    examples = _example_photos(scores)
    pool_ids = pl.concat(
        pl.read_parquet(snapshot / name / PREDICTIONS, columns=["id"])["id"] for name in PHOTO_POOLS
    )
    photo_scores = _photo_scores(scores, pl.concat([pool_ids, examples["id"]]).unique())
    written = _write_landscapes(snapshot, photo_scores, _legends(snapshot))
    pools = [hub_variant(snapshot / name, name) for name in PHOTO_POOLS]
    written += render_landscape_figures(pools, snapshot)
    photos = examples.join(photo_scores, on="id")
    picks = pick_examples(photos.drop("image", "id"), tenth_ranges(pools[0]))
    images = dict(zip(photos["id"], photos["image"].struct.field("bytes"), strict=True))
    written += render_examples(picks, images, snapshot)
    _commit(
        _uploads(written, snapshot),
        "Score the photo evals per landscape-score bin, per class and to a baseline",
        parent=head,
    )


def _example_photos(folder: Path) -> pl.DataFrame:  # pragma: no cover
    """Download the scores and the example shards once; return the shards' photos."""
    hub.snapshot(
        settings.PHOTO_DATASET,
        ["scores/*", *(f"data/{shard}" for shard in EXAMPLE_SHARDS)],
        revision=settings.PHOTO_SCORES_REVISION,
        local_dir=folder,
        max_workers=4,
    )
    return pl.concat(
        pl.read_parquet(
            folder / "data" / shard,
            columns=["platform", "photo_id", "license", "image"],
        )
        for shard in EXAMPLE_SHARDS
    ).with_columns(id=pl.concat_str(["platform", "photo_id"], separator="/"))


def _uploads(paths: list[Path], snapshot: Path) -> list[CommitOperationAdd]:
    """Return one upload per file, at its path relative to the dataset snapshot."""
    return [CommitOperationAdd(path.relative_to(snapshot).as_posix(), str(path)) for path in paths]


def _write_landscapes(
    snapshot: Path, scores: pl.DataFrame, legends: dict[str, Legend]
) -> list[Path]:  # pragma: no cover
    """Score each photo pool per landscape-score bin and write its tables into it."""
    written = []
    for name in PHOTO_POOLS:
        folder = snapshot / name
        model, knn_answers = read_answers(folder / PREDICTIONS, folder / KNN_DIR / PREDICTIONS)
        print(f"{name}: {model.height:,} photos")  # noqa: T201
        legend = legends[_published_record(folder).task]
        tables = landscape(model, knn_answers, scores, legend)
        written += write_landscape(folder, tables)
    return written


# The (LFM, Gemma) folders of each eval and kind of sentence.
SENTENCE_PAIRS = tuple(
    (f"{name}", f"{name.removesuffix('/lfm')}/gemma")
    for name in ROOT_POOLS
    if "/sentences/" in name and name.endswith("/lfm")
)


# The published files of a sentence pool that its shared scores are read from.
SHARED_INPUTS = ("summary.json", PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}")


@app.command("shared", help="Score LFM and Gemma pools on their shared sentences, one commit")
def _shared(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit.
    head = _snapshot(
        snapshot,
        [f"*/sentences/*/{path}" for path in SHARED_INPUTS],
    )
    legends = _legends(snapshot)
    written = [
        path
        for pair in SENTENCE_PAIRS
        for path in _write_shared_pair([snapshot / name for name in pair], legends)
    ]
    _commit(
        _uploads(written, snapshot),
        "Score each LFM and Gemma pool on the sentences both samples hold",
        parent=head,
    )


def _write_shared_pair(folders: list[Path], legends: dict[str, Legend]) -> list[Path]:  # pragma: no cover
    """Score both pools of a pair on their shared sentences; write into each."""
    answers = [read_answers(folder / PREDICTIONS, folder / KNN_DIR / PREDICTIONS) for folder in folders]
    ids = shared_ids(answers[0][0]["id"], answers[1][0]["id"])
    legend = legends[_published_record(folders[0]).task]
    print(f"{folders[0].parent}: {ids.len():,} shared sentences")  # noqa: T201
    return [
        write_shared(folder, shared_scores(model, knn, ids, legend))
        for folder, (model, knn) in zip(folders, answers, strict=True)
    ]


def _photo_scores(folder: Path, ids: pl.Series) -> pl.DataFrame:  # pragma: no cover
    """Return the landscape scores of ``ids`` from the downloaded ``scores/``.

    The scores cover about 80 million photos, so each shard is cut down as it is read.
    """
    return pl.concat(
        photo_scores(pl.read_parquet(path, columns=["platform", "photo_id", "score_landscape"])).filter(
            pl.col("id").is_in(ids.implode())
        )
        for path in sorted((folder / "scores").rglob("*.parquet"))
    )


@app.command(
    "ablate-filters", help="Score every sentence pool without each noise filter's sentences, one commit"
)
def _ablate_filters(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the pools' answers and of the corpus, then one commit.
    head = _snapshot(snapshot, [f"{pool}/{path}" for pool in FILTER_POOLS for path in RESCORE_INPUTS])
    flags = read_flags()
    legends = _legends(snapshot)
    written = [
        path
        for pool in FILTER_POOLS
        for path in rescore_pool(
            snapshot / pool, pool, flags, legends[_published_record(snapshot / pool).task]
        )
    ]
    _commit(
        _uploads(written, snapshot),
        "Score each sentence pool without each noise filter's sentences",
        parent=head,
    )


@app.command(
    "ablate-knn", help="Search the nearest neighbours again without each noise filter's sentences (GPU)"
)
def _ablate_knn(
    root: Root,
    pool: Annotated[
        str, _choice(FILTER_POOLS, "--pool", help_text="The pool folder the root's run was published as")
    ],
) -> None:  # pragma: no cover
    # The pool is named, not read from the root: early roots record folder names of an earlier layout.
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    # The k of the published search, as in the rescoring: the job's node root holds no knn/.
    k = best_k(pl.read_parquet(hub.download(settings.RESULTS_DATASET, f"{pool}/{KNN_METRICS}")))
    table = rerun(_sets(root, legend), read_flags(), legend, nearest=GpuNearest(), k=k)
    path = root / FILTERS_RERUN
    path.parent.mkdir(parents=True, exist_ok=True)
    table.select(pl.lit(pool).alias("pool"), pl.all()).write_parquet(path)
    print(table.filter(pl.col("level") == 1, pl.col("metric") == "macro_f1"))  # noqa: T201
    # Each root commits its own file, so jobs on several roots do not conflict.
    _commit(
        [CommitOperationAdd(f"{pool}/{FILTERS_RERUN}", str(path))],
        f"Search {pool} again without each noise filter",
    )


@app.command("ablation-card", help="Put the noise-filter audit into the root card, one commit")
def _ablation_card(snapshot: Snapshot) -> None:  # pragma: no cover
    head = _snapshot(snapshot, ["README.md", *(f"{pool}/{FILTERS_DIR}/*" for pool in FILTER_POOLS)])
    files = HfApi(token=_token()).list_repo_files(
        settings.RESULTS_DATASET, repo_type="dataset", revision=head
    )
    pools = {name: tables for name in FILTER_POOLS if (tables := read_pool_filters(snapshot / name))}
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    card = splice(readme, filters_section(pools), filters_configs(files))
    _commit(comparison_operations(card), "Add the noise-filter audit to the root card", parent=head)


def _snapshot(snapshot: Path, patterns: list[str]) -> str | None:  # pragma: no cover
    """Download the published files that match, at the head; return the head."""
    head = HfApi(token=_token()).repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    return head


def _legends(snapshot: Path) -> dict[str, Legend]:  # pragma: no cover
    return {
        "eunis": load_legend(_eunis_legend(snapshot)),
        "worldcover": load_legend(worldcover_legend()),
    }


def _published_record(folder: Path) -> RunRecord:  # pragma: no cover
    written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return RunRecord(
        landuse=written["landuse"],
        task=written.get("task", "eunis"),
        unit=written.get("unit", "sentence"),
    )


@app.command("publish-comparison", help="Upload both pools and the comparison, one commit")
def _publish_comparison(
    roots: Annotated[
        list[Path], typer.Option("--root", help="A run root; repeat for each, the first one leads")
    ],
    pending: Pending = None,
    tag: Annotated[str, typer.Option(help="Tag the published commit, for example v1.0")] = "",
) -> None:  # pragma: no cover
    # The root card lists the pools in the order given; the first one leads.
    variants = [_variant(root) for root in roots]
    uploads = [
        op
        for root, variant in zip(roots, variants, strict=True)
        for op in operations(root / "final", _experiment_folders(root), prefix=variant.prefix)
    ]
    readme = render_comparison(variants, pending or [])
    existing = HfApi().list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    commit = _commit(
        [*uploads, *comparison_operations(readme), *legacy_deletions(existing)],
        "Publish every pool and the root card",
    )
    _tag(commit, tag)


def _tag(commit: str, tag: str) -> None:  # pragma: no cover
    """Tag the published commit, when a tag is given."""
    if tag:
        HfApi(token=_token()).create_tag(
            settings.RESULTS_DATASET, tag=tag, revision=commit, repo_type="dataset"
        )


def _experiment_folders(root: Path) -> list[Path]:  # pragma: no cover
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]


def _token() -> str:
    """Return the Hub token: ``HF_TOKEN``, else the file ``HF_TOKEN_PATH`` (default ``~/.hf_token``)."""
    path = os.environ.get("HF_TOKEN_PATH") or Path.home() / ".hf_token"
    return os.environ.get("HF_TOKEN") or Path(path).read_text(encoding="utf-8").strip()


def _commit(commit_operations: list, message: str, parent: str | None = None) -> str:  # pragma: no cover
    """Make one Hub commit and return its id, refused if ``parent`` is not the head."""
    info = HfApi(token=_token()).create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=commit_operations,
        commit_message=message,
        parent_commit=parent,
    )
    return info.oid
