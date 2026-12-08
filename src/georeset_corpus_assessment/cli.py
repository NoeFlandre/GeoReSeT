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
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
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
from georeset_corpus_assessment.card import LANGUAGES, KnnResults, PlaceResults
from georeset_corpus_assessment.comparison import Variant, render_comparison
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


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and dispatch to one command."""
    args = _build_parser().parse_args(argv)
    args.handler(args)
    return 0


def _command(
    commands: argparse._SubParsersAction,
    name: str,
    help_text: str,
    handler: Callable[[argparse.Namespace], None],
    *,
    root: bool = True,
) -> argparse.ArgumentParser:
    """Add one command and its handler; most commands work on a run ``--root``."""
    command = commands.add_parser(name, help=help_text)
    if root:
        command.add_argument("--root", type=Path, required=True)
    command.set_defaults(handler=handler)
    return command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="georeset-assess")
    commands = parser.add_subparsers(required=True)
    _add_prepare_commands(commands)
    _add_run_commands(commands)
    _add_knn_commands(commands)
    _add_publish_commands(commands)
    _add_quality_commands(commands)
    return parser


def _add_prepare_commands(commands: argparse._SubParsersAction) -> None:
    rounds = tuple(settings.LABELLING_ROUNDS)
    worldcover = _command(commands, "prepare-worldcover", "WorldCover pool", _prepare_worldcover)
    worldcover.add_argument("--parts", type=int, default=16)
    worldcover.add_argument("--workers", type=int, default=16)
    worldcover.add_argument("--oversample", type=int, default=140_000)
    worldcover.add_argument("--round", choices=rounds, required=True)
    worldcover.add_argument("--landuse", choices=("yes", "no"), default="yes")

    translated = _command(
        commands,
        "prepare-translated",
        "Translated pool and its matched English pool",
        _prepare_translated,
        root=False,
    )
    translated.add_argument("--source", type=Path, required=True)
    translated.add_argument("--round", choices=rounds, required=True)
    translated.add_argument("--task", choices=("eunis", "worldcover"), required=True)
    translated.add_argument("--translated", type=Path, required=True)
    translated.add_argument("--matched", type=Path, required=True)
    translated.add_argument("--workers", type=int, default=16)
    translated.add_argument("--oversample", type=int, default=140_000)

    prepare = _command(commands, "prepare", "Build the order and legend", _prepare)
    prepare.add_argument("--parts", type=int, default=16)
    prepare.add_argument("--landuse", choices=settings.LANDUSE_CHOICES, default="yes")
    prepare.add_argument(
        "--round",
        choices=rounds,
        default=settings.DEFAULT_ROUND,
        help="The labelling round whose land-use decisions pick the sentences",
    )

    photos = _command(
        commands,
        "prepare-photos",
        "Build the photo pool and order",
        _prepare_photos,
        root=False,
    )
    for name in ("--compact", "--index", "--raster", "--out"):
        photos.add_argument(name, type=Path, required=True)

    worldcover_photos = _command(
        commands,
        "prepare-photos-worldcover",
        "Build the WorldCover photo pool and order",
        _prepare_photos_worldcover,
        root=False,
    )
    for name in ("--compact", "--index", "--out"):
        worldcover_photos.add_argument(name, type=Path, required=True)
    worldcover_photos.add_argument("--workers", type=int, default=16)
    worldcover_photos.add_argument("--oversample", type=int, default=130_000)

    photo_root = _command(commands, "photo-root", "Set up one captioner's run", _photo_root, root=False)
    photo_root.add_argument("--prepared", type=Path, required=True)
    photo_root.add_argument("--root", type=Path, required=True)
    photo_root.add_argument("--captioner", choices=sorted(CAPTIONERS), required=True)
    photo_root.add_argument("--legend", type=Path)
    photo_root.add_argument("--task", choices=("eunis", "worldcover"), default="eunis")
    photo_root.add_argument("--revision", default=settings.PHOTO_DATASET_REVISION)


def _add_run_commands(commands: argparse._SubParsersAction) -> None:
    work_cmd = _command(commands, "work", "Answer queued items on one GPU", _work)
    work_cmd.add_argument("--job", required=True)
    work_cmd.add_argument("--model-dir", type=Path, required=True)
    work_cmd.add_argument("--walltime-minutes", type=int, required=True)
    work_cmd.add_argument("--memory-mib", type=int, required=True)
    work_cmd.add_argument("--gpu", required=True)

    control = _command(commands, "control", "Run the controller loop", _control)
    control.add_argument("--hours", type=float, required=True)
    control.add_argument(
        "--publish",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Publish when every item is in; else only score (COLLECTED)",
    )


def _add_knn_commands(commands: argparse._SubParsersAction) -> None:
    _command(commands, "knn-vectors", "Keep the pool's vectors", _knn_vectors)
    _command(
        commands,
        "sample-shapes",
        "Keep the polygons of the sample, for its map (CPU)",
        _sample_shapes,
    )
    embed = _command(
        commands,
        "knn-embed",
        "Embed the pool sentences with no stored vector (GPU)",
        _knn_embed,
    )
    embed.add_argument("--model-dir", type=Path, required=True)
    # Photo captions are embedded up to 4,096 tokens, as in the photo dataset.
    embed.add_argument("--max-tokens", type=int, default=512)
    _command(commands, "knn", "Run the KNN evaluation on one GPU", _knn)
    _command(commands, "knn-places", "Run the per-place KNN on one GPU", _knn_places)


def _add_publish_commands(commands: argparse._SubParsersAction) -> None:
    _command(commands, "fetch", "Download the published results", _fetch)
    _command(commands, "finalize", "Score and write the card", _finalize)
    _command(commands, "publish", "Upload one pool to the Hub", _publish)

    redraw = _command(
        commands,
        "redraw-maps",
        "Redraw every published map, in one commit",
        _redraw_maps,
        root=False,
    )
    redraw.add_argument("--snapshot", type=Path, required=True)
    redraw.add_argument(
        "--shapes",
        nargs="*",
        default=[],
        metavar="FOLDER=ROOT",
        help="The run root whose shapes.parquet holds a folder's polygons",
    )

    comparison = _command(
        commands,
        "publish-comparison",
        "Upload both pools and the comparison, one commit",
        _publish_comparison,
        root=False,
    )
    comparison.add_argument("--roots", type=Path, nargs="+", required=True)
    comparison.add_argument("--pending", nargs="*", default=[], help="Runs still to come, one line each")
    comparison.add_argument("--tag", default="", help="Tag the published commit, for example v1.0")
    refresh = _command(
        commands,
        "refresh-card",
        "Rebuild the root card from the published pools, one commit",
        _refresh_card,
        root=False,
    )
    refresh.add_argument("--pending", nargs="*", default=[], help="Runs still to come, one line each")
    landscaped = _command(
        commands,
        "landscape",
        "Score the photo evals per landscape-score bin and publish, one commit",
        _landscape,
        root=False,
    )
    landscaped.add_argument("--snapshot", type=Path, required=True)
    landscaped.add_argument("--scores", type=Path, required=True, help="Local copy of the photo scores")
    shared = _command(
        commands,
        "shared",
        "Score LFM and Gemma pools on their shared sentences, one commit",
        _shared,
        root=False,
    )
    shared.add_argument("--snapshot", type=Path, required=True)

    translated = _command(
        commands,
        "card-translated",
        "Splice the translated runs' section into the root card",
        _translated_card,
        root=False,
    )
    translated.add_argument("--roots", type=Path, nargs="+", required=True)
    translated.add_argument(
        "--english",
        nargs="+",
        required=True,
        help="Published folders of the English runs of the whole map",
    )
    translated.add_argument("--snapshot", type=Path, required=True)


def _add_quality_commands(commands: argparse._SubParsersAction) -> None:
    quality = commands.add_parser("quality", help="Text quality audit")
    audit = quality.add_subparsers(required=True)
    score = _command(audit, "score", "Score one sample", _quality_score, root=False)
    score.add_argument("--dataset", choices=DATASETS, required=True)
    score.add_argument("--out", type=Path, required=True)
    report = _command(audit, "report", "Summary and boxplots", _quality_report, root=False)
    report.add_argument("--scores", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    card = _command(
        audit,
        "card",
        "Add the audit to the live root card, with its figures",
        _quality_card,
        root=False,
    )
    card.add_argument("--report", type=Path, required=True)


def _quality_score(args: argparse.Namespace) -> None:  # pragma: no cover
    score_dataset(args.dataset, args.out)


def _quality_report(args: argparse.Namespace) -> None:  # pragma: no cover
    report_scores(args.scores, args.out)


def _quality_card(args: argparse.Namespace) -> None:  # pragma: no cover
    publish_quality_card(args.report)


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


def _prepare_worldcover(args: argparse.Namespace) -> None:  # pragma: no cover
    decisions = _read_source([settings.LABELLING_ROUNDS[args.round]], DECISION_COLUMNS)
    landuse = landuse_ids(decisions, args.landuse)
    files = _source_files("data/")
    pool = pl.concat(
        [
            add_cells(
                select_sentences(
                    _read_source(select_part(files, part, args.parts), SENTENCE_COLUMNS),
                    landuse,
                )
            )
            for part in range(args.parts)
        ],
        how="vertical",
    )
    shapes = _read_source(_source_files("polygons/shapes/"), ["polygon_id", "geometry"])
    order = _worldcover_order(
        round_robin(pool, settings.SEED).head(args.oversample),
        shapes,
        args.root,
        args.workers,
    )
    order.write_parquet(args.root / "order.parquet")
    pool.select("id", "text", "cell", "polygon_id").write_parquet(args.root / "pool.parquet")
    worldcover_legend().write_parquet(args.root / "legend.parquet")
    record = {
        "landuse": args.landuse,
        "round": args.round,
        "task": "worldcover",
        "folder": worldcover_folder(args.landuse, args.round),
    }
    write_record(args.root, record)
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


def _prepare_translated(args: argparse.Namespace) -> None:  # pragma: no cover
    """Write the translated run's root and the matched English run's root.

    Both read one local copy of the corpus at the pinned revision (``--source``),
    so the sentences are read once for both. The matched English sample takes
    the cells of the translated sample, with the same sampler and seed.
    """
    decisions = _local(args.source, settings.LABELLING_ROUNDS[args.round], DECISION_COLUMNS)
    landuse = landuse_ids(decisions.collect(), "yes")
    columns = [*SENTENCE_COLUMNS, *TRANSLATION_COLUMNS]
    sentences = (
        _local(args.source, "data/*/*/*.parquet", columns)
        .filter(pl.col("polygon_ids").list.len() == 1)
        .collect()
    )
    pools = {kind: select_sentences(sentences, landuse, kind) for kind in (NLLB, ORIGINAL)}
    prepare = _eunis_runs if args.task == "eunis" else _worldcover_runs
    pools, orders, legend = prepare(args, pools)
    roots = {NLLB: (args.translated, "translated"), ORIGINAL: (args.matched, "matched")}
    for kind, (root, sentences_kind) in roots.items():
        _write_run(root, orders[kind], legend, args, sentences_kind)
        _write_pool(root, pools[kind], keep=args.task == "eunis")


Runs = tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame], pl.DataFrame]


def _eunis_runs(args: argparse.Namespace, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools with gold, both orders and the EUNIS legend."""
    labels = _local(args.source, "polygons/eunis/*.parquet", LABEL_COLUMNS)
    labels = compact_labels(labels.collect())
    pools = {kind: add_cells(attach_gold(pool, labels)) for kind, pool in pools.items()}
    translated = round_robin(pools[NLLB], settings.SEED).head(settings.LIMIT)
    matched = matched_order(pools[ORIGINAL], translated, settings.SEED)
    orders = {NLLB: translated, ORIGINAL: matched.head(settings.LIMIT)}
    return pools, orders, _eunis_legend(args.translated)


def _worldcover_runs(args: argparse.Namespace, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools, both orders labelled with WorldCover, and its legend."""
    pools = {kind: add_cells(pool) for kind, pool in pools.items()}
    shapes = _local(args.source, "polygons/shapes/*.parquet", ["polygon_id", "geometry"]).collect()
    head = round_robin(pools[NLLB], settings.SEED).head(args.oversample)
    translated = _worldcover_order(head, shapes, args.translated, args.workers)
    head = matched_order(pools[ORIGINAL], translated, settings.SEED)
    matched = _worldcover_order(head.head(args.oversample), shapes, args.matched, args.workers)
    return pools, {NLLB: translated, ORIGINAL: matched}, worldcover_legend()


def _write_run(
    root: Path,
    order: pl.DataFrame,
    legend: pl.DataFrame,
    args: argparse.Namespace,
    sentences: str,
) -> None:  # pragma: no cover
    """Write one run's order, legend and record."""
    root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(root / "order.parquet")
    legend.write_parquet(root / "legend.parquet")
    record = {
        "landuse": "yes",
        "round": args.round,
        "task": args.task,
        "sentences": sentences,
        "folder": sentences_folder(args.task, sentences, args.round),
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


def _prepare(args: argparse.Namespace) -> None:  # pragma: no cover
    labels = _read_source(_source_files("polygons/eunis/"), LABEL_COLUMNS)
    decisions = _read_source([settings.LABELLING_ROUNDS[args.round]], DECISION_COLUMNS)
    landuse = landuse_ids(decisions, args.landuse)
    sentence_files = _source_files("data/")
    parts = [
        build_pool(
            _read_source(select_part(sentence_files, part, args.parts), SENTENCE_COLUMNS),
            labels,
            landuse,
        )
        for part in range(args.parts)
    ]
    pool = pl.concat(parts, how="vertical")
    order = round_robin(pool, settings.SEED).head(settings.LIMIT)
    args.root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(args.root / "order.parquet")
    pool.select(POOL_COLUMNS).write_parquet(args.root / "pool.parquet")
    write_record(args.root, {"landuse": args.landuse, "round": args.round})
    _eunis_legend(args.root).write_parquet(args.root / "legend.parquet")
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


def _prepare_photos_worldcover(args: argparse.Namespace) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(args.index),
        captions_of(args.compact, "gemma"),
        captions_of(args.compact, "lfm"),
    )
    head = round_robin(keyed_photos(photos), settings.SEED).head(args.oversample)
    raster = _write_worldcover_vrt(args.out)
    codes = label_points(head["lon"].to_list(), head["lat"].to_list(), raster, args.workers)
    labelled = labelled_head(head, codes, len(codes))
    pool = labelled.select("id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon")
    order = labelled.head(settings.LIMIT).join(texts_of(photos), on="id", how="left")
    pool.write_parquet(args.out / "pool.parquet")
    order.write_parquet(args.out / "order.parquet")
    sizes = f"paired {photos.height:,}, labelled {pool.height:,}, order {order.height:,}"
    print(sizes)  # noqa: T201


def _prepare_photos(args: argparse.Namespace) -> None:  # pragma: no cover
    compact = args.compact
    photos = paired_photos(
        stored_index(args.index),
        captions_of(compact, "gemma"),
        captions_of(compact, "lfm"),
    )
    photos = gold_codes_of(photos, args.raster)
    pool = eligible_pool(photos)
    order = sampled_order(pool, texts_of(photos), settings.SEED, settings.LIMIT)
    args.out.mkdir(parents=True, exist_ok=True)
    pool.write_parquet(args.out / "pool.parquet")
    order.write_parquet(args.out / "order.parquet")
    print(f"eligible {pool.height:,} photos, order {order.height:,}")  # noqa: T201


def _photo_root(args: argparse.Namespace) -> None:  # pragma: no cover
    args.root.mkdir(parents=True, exist_ok=True)
    order = pl.read_parquet(args.prepared / "order.parquet")
    for_captioner(order, args.captioner).write_parquet(args.root / "order.parquet")
    pl.read_parquet(args.prepared / "pool.parquet").write_parquet(args.root / "pool.parquet")
    folder = photo_folder(args.captioner, args.task)
    if args.task == "worldcover":
        worldcover_legend().write_parquet(args.root / "legend.parquet")
    else:
        shutil.copyfile(args.legend, args.root / "legend.parquet")
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": args.captioner,
        "task": args.task,
        "folder": folder,
        "source_revision": args.revision,
    }
    write_record(args.root, record)


def _work(args: argparse.Namespace) -> None:  # pragma: no cover
    from georeset_corpus_assessment.engine import VllmEngine  # noqa: PLC0415

    started = time.monotonic()
    record = RunRecord.read(args.root)
    engine = VllmEngine(args.model_dir, args.memory_mib)
    job = WorkerJob(
        order=pl.read_parquet(args.root / "order.parquet"),
        legend=load_legend(pl.read_parquet(args.root / "legend.parquet")),
        engine=engine,
        root=args.root,
        job_id=args.job,
        config=RunConfig(
            model_id=settings.MODEL_ID,
            model_revision=settings.MODEL_REVISION,
            dataset_revision=record.dataset_revision,
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=args.gpu,
            task=record.task,
        ),
        item_size=settings.ITEM_SIZE,
    )
    limits = Limits(
        deadline=started + (args.walltime_minutes - STOP_BEFORE_END_MINUTES) * 60,
        idle_seconds=IDLE_MINUTES * 60,
        claim_count=claim_count(max_num_seqs(args.memory_mib), settings.ITEM_SIZE),
    )
    finished = work(job, limits, time.monotonic, time.sleep, _now)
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


def _control(args: argparse.Namespace) -> None:  # pragma: no cover
    setup = Setup(
        items=settings.LIMIT // settings.ITEM_SIZE,
        item_size=settings.ITEM_SIZE,
        results=args.root / "results",
        clusters=settings.CLUSTERS,
    )
    setup.results.mkdir(parents=True, exist_ok=True)
    grid = Grid(run=_run, root=home_relative(args.root, Path.home()))
    memory_file = args.root / "controller.json"
    stop_at = time.monotonic() + args.hours * 3600
    while time.monotonic() < stop_at:
        memory = load_memory(memory_file.read_text() if memory_file.exists() else "")
        report = cycle(grid, setup, memory, datetime.now().astimezone())
        _write_atomic(memory_file, dump_memory(memory))
        _write_atomic(args.root / "status.json", json.dumps(report, indent=1))
        if report["finished"]:
            _finish(args)
            return
        time.sleep(CYCLE_SECONDS)


def _finish(args: argparse.Namespace) -> None:  # pragma: no cover
    """Score the collected run, publish it unless held, and mark the root."""
    _finalize(args)
    if args.publish:
        _publish(args)
    (args.root / ("PUBLISHED" if args.publish else "COLLECTED")).touch()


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


def _knn_vectors(args: argparse.Namespace) -> None:  # pragma: no cover
    """Keep the corpus vectors of the pool's texts, from one copy of their folder."""
    pool = _knn_pool(args.root, ["id", "text"])
    sentences = RunRecord.read(args.root).sentences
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
    fill_by_text(pool, vectors).write_parquet(args.root / "vectors.parquet")


def _shapes(root: Path) -> list:  # pragma: no cover
    """Return the polygons of the sample, when ``sample-shapes`` has kept them."""
    path = root / SHAPES_FILE
    if not path.exists():
        return []
    import shapely  # noqa: PLC0415

    return list(shapely.from_wkb(pl.read_parquet(path)["geometry"].to_list()))


def _sample_shapes(args: argparse.Namespace) -> None:  # pragma: no cover
    wanted = pl.read_parquet(args.root / "order.parquet")["polygon_id"].unique()
    kept = [
        _kept_rows(name, settings.SOURCE_DATASET_REVISION, "polygon_id", wanted)
        for name in _source_files("polygons/shapes/")
    ]
    shapes = pl.concat(kept).select("polygon_id", "geometry")
    shapes.write_parquet(args.root / SHAPES_FILE)
    print(f"shapes {shapes.height:,} of {wanted.len():,} polygons")  # noqa: T201


def _knn_embed(args: argparse.Namespace) -> None:  # pragma: no cover
    from georeset_corpus_assessment.embedding import (  # noqa: PLC0415
        VllmEncoder,
        embed_missing,
    )

    pool = _knn_pool(args.root, ["id", "text"])
    stored = args.root / "vectors.parquet"
    vectors = pl.read_parquet(stored) if stored.exists() else pl.DataFrame(schema={"id": pl.String})
    filled, record = embed_missing(pool, vectors, VllmEncoder(args.model_dir, args.max_tokens))
    temporary = stored.with_suffix(".tmp.parquet")
    filled.write_parquet(temporary)
    temporary.replace(stored)
    _write_atomic(args.root / "embedded.json", json.dumps(record, indent=1))
    print(record)  # noqa: T201


def _sets(root: Path, legend: Legend) -> Sets:  # pragma: no cover
    pool = _knn_pool(root)
    parents = with_parent(pool)["parent"].to_list()
    return build_sets(
        pool,
        pl.read_parquet(root / "order.parquet"),
        read_vectors(root),
        legend=legend,
        area=choose_test_area(parents, settings.SEED, TEST_SHARE),
    )


def _write(folder: Path, tables: dict[str, pl.DataFrame], summary: dict) -> None:  # pragma: no cover
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, tables["metrics"], sep="\n")  # noqa: T201


def _knn(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    sets = _sets(args.root, legend)
    report = run_knn(sets, legend=legend, nearest=GpuNearest())
    tables = {
        "predictions": report.predictions,
        "neighbours": report.neighbours,
        "metrics": report.metrics,
        "regions": sets.regions,
    }
    if "language" in sets.test.columns:
        order = pl.read_parquet(args.root / "order.parquet", columns=["language"])
        languages = top_languages(order)
        tables["languages"] = score_languages(report.predictions, sets.test, legend, languages)
    _write(args.root / KNN_DIR, tables, sets.summary)


def _knn_places(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    report = run_places(_sets(args.root, legend), legend=legend, nearest=GpuNearest())
    tables = {"predictions": report.predictions, "metrics": report.metrics}
    _write(args.root / PLACES_DIR, tables, report.summary)


def _fetch(args: argparse.Namespace) -> None:  # pragma: no cover
    # The published answers become the one result item that finalize reads.
    path = f"{RunRecord.read(args.root).prefix}{PREDICTIONS}"
    hub.snapshot(settings.RESULTS_DATASET, [path], local_dir=args.root / "published")
    (args.root / "results").mkdir(exist_ok=True)
    (args.root / "published" / path).rename(args.root / "results" / "item-00000.parquet")


def _finalize(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    record = RunRecord.read(args.root)
    pool = record.pool or _knn_pool(args.root, ["id"]).height
    knn, places = _knn_and_places(args.root)
    order = pl.read_parquet(args.root / "order.parquet")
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
        shapes=_shapes(args.root),
        sentences=record.sentences,
        sources=sources,
    )
    final = args.root / "final"
    metrics = finalize(args.root / "results", final, inputs)
    model, knn_answers = read_answers(final / PREDICTIONS, args.root / KNN_DIR / PREDICTIONS)
    sources = _sources(args.root, record, model["id"])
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


def _translated_card(args: argparse.Namespace) -> None:  # pragma: no cover
    """Splice the translated runs' section and configs into the live root card.

    The English runs of the whole map are read from their published folders, in
    one download. The commit names the card it read as its parent, so it is
    refused, and retried on a fresh read, when the card moved meanwhile.
    """
    runs = [_variant(root) for root in args.roots]
    english = _published_runs(args.english, args.snapshot)
    section = translation_section([*runs, *english], _languages_of(args.roots))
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


def _publish(args: argparse.Namespace) -> None:  # pragma: no cover
    record = RunRecord.read(args.root)
    _commit(
        operations(args.root / "final", _experiment_folders(args.root), prefix=record.prefix),
        record.commit_message,
    )


def _redraw_maps(args: argparse.Namespace) -> None:  # pragma: no cover
    # One download of the files the maps need, then one commit of every map.
    hub.snapshot(
        settings.RESULTS_DATASET,
        [f"*/{PREDICTIONS}", "*/summary.json", "*/knn/regions.parquet"],
        local_dir=args.snapshot,
    )
    roots = dict(pair.split("=", 1) for pair in args.shapes)
    shapes = {folder: _shapes(Path(root)) for folder, root in roots.items()}
    uploads = redraw_operations(args.snapshot, load_land(), shapes)
    print(f"maps {len(uploads)}")  # noqa: T201
    _commit(uploads, "Redraw every map in one design, unwrapping the antimeridian")


def _refresh_card(args: argparse.Namespace) -> None:  # pragma: no cover
    print(publish_root_card(args.pending))  # noqa: T201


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


def _landscape(args: argparse.Namespace) -> None:  # pragma: no cover
    # One download of the photo pools, one of the scores and example shards, then
    # one commit.
    head = _snapshot(
        args.snapshot,
        [f"{name}/{path}" for name in PHOTO_POOLS for path in PHOTO_POOL_FILES],
    )
    examples = _example_photos(args.scores)
    pool_ids = pl.concat(
        pl.read_parquet(args.snapshot / name / PREDICTIONS, columns=["id"])["id"] for name in PHOTO_POOLS
    )
    scores = _photo_scores(args.scores, pl.concat([pool_ids, examples["id"]]).unique())
    written = _write_landscapes(args.snapshot, scores, _legends(args.snapshot))
    pools = [hub_variant(args.snapshot / name, name) for name in PHOTO_POOLS]
    written += render_landscape_figures(pools, args.snapshot)
    photos = examples.join(scores, on="id")
    picks = pick_examples(photos.drop("image", "id"), tenth_ranges(pools[0]))
    images = dict(zip(photos["id"], photos["image"].struct.field("bytes"), strict=True))
    written += render_examples(picks, images, args.snapshot)
    _commit(
        _uploads(written, args.snapshot),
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


def _shared(args: argparse.Namespace) -> None:  # pragma: no cover
    # One download of the sentence answers, then one commit.
    head = _snapshot(
        args.snapshot,
        [f"*/sentences/*/{path}" for path in SHARED_INPUTS],
    )
    legends = _legends(args.snapshot)
    written = [
        path
        for pair in SENTENCE_PAIRS
        for path in _write_shared_pair([args.snapshot / name for name in pair], legends)
    ]
    _commit(
        _uploads(written, args.snapshot),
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


def _publish_comparison(args: argparse.Namespace) -> None:  # pragma: no cover
    # The root card lists the pools in the order given; the first one leads.
    variants = [_variant(root) for root in args.roots]
    uploads = [
        op
        for root, variant in zip(args.roots, variants, strict=True)
        for op in operations(root / "final", _experiment_folders(root), prefix=variant.prefix)
    ]
    readme = render_comparison(variants, args.pending)
    existing = HfApi().list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    commit = _commit(
        [*uploads, *comparison_operations(readme), *legacy_deletions(existing)],
        "Publish every pool and the root card",
    )
    _tag(commit, args.tag)


def _tag(commit: str, tag: str) -> None:  # pragma: no cover
    """Tag the published commit, when a tag is given."""
    if tag:
        HfApi(token=_token()).create_tag(
            settings.RESULTS_DATASET, tag=tag, revision=commit, repo_type="dataset"
        )


def _experiment_folders(root: Path) -> list[Path]:  # pragma: no cover
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]


def _token() -> str:  # pragma: no cover
    return os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()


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


if __name__ == "__main__":
    raise SystemExit(main())
