"""The ``prepare*`` and ``photo-root`` commands: each run's pool, sample order, legend and record."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.cli.hub_io import eunis_legend, read_source, source_files
from georeset_corpus_assessment.cli.options import ROUNDS, TASKS, Folder, Root, Round, Workers, choice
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
    select_part,
)
from georeset_corpus_assessment.publish import (
    photo_folder,
    sentences_folder,
    worldcover_folder,
)
from georeset_corpus_assessment.record import RECORD_FILE, write_record
from georeset_corpus_assessment.sampling import matched_order, round_robin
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

app = typer.Typer()


POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]


@app.command("prepare-worldcover", help="WorldCover pool")
def _prepare_worldcover(
    root: Root,
    round_: Round,
    parts: Workers = 16,
    workers: Workers = 16,
    oversample: Workers = 140_000,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
) -> None:  # pragma: no cover
    decisions = read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    files = source_files("data/")
    pool = pl.concat(
        [
            add_cells(
                select_sentences(
                    read_source(select_part(files, part, parts), SENTENCE_COLUMNS),
                    relevant,
                )
            )
            for part in range(parts)
        ],
        how="vertical",
    )
    shapes = read_source(source_files("polygons/shapes/"), ["polygon_id", "geometry"])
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
    task: Annotated[str, choice(TASKS)],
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
    return pools, orders, eunis_legend(run.translated)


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


@app.command("prepare", help="Build the order and legend")
def _prepare(
    root: Root,
    parts: Workers = 16,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
    round_: Annotated[
        str,
        choice(
            ROUNDS, "--round", help_text="The labelling round whose land-use decisions pick the sentences"
        ),
    ] = settings.DEFAULT_ROUND,
) -> None:  # pragma: no cover
    labels = read_source(source_files("polygons/eunis/"), LABEL_COLUMNS)
    decisions = read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    sentence_files = source_files("data/")
    pools = [
        build_pool(
            read_source(select_part(sentence_files, part, parts), SENTENCE_COLUMNS),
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
    eunis_legend(root).write_parquet(root / "legend.parquet")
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
    captioner: Annotated[str, choice(tuple(sorted(CAPTIONERS)))],
    legend: Annotated[Path | None, typer.Option()] = None,
    task: Annotated[str, choice(TASKS)] = "eunis",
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
