"""Nearest neighbours: vectors, polygons, the search per text and per place, the location baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import polars as pl
import typer
from georeset_common.log import say
from huggingface_hub import (
    CommitOperationAdd,
)

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.cli.files import SHAPES_FILE, knn_pool, write_atomic
from georeset_corpus_assessment.cli.hub_io import (
    commit_to_hub,
    kept_rows,
    load_legends,
    snapshot_head,
    source_files,
    uploads_of,
)
from georeset_corpus_assessment.cli.options import Folder, Root, Snapshot, Workers, choice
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
from georeset_corpus_assessment.legend import Legend, load_legend
from georeset_corpus_assessment.location import (
    compare_pools,
    location_configs,
    location_inputs,
    location_section,
    run_located,
    sphere_vectors,
)
from georeset_corpus_assessment.places import run_places
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PLACES_DIR,
    comparison_operations,
)
from georeset_corpus_assessment.record import RunRecord
from georeset_corpus_assessment.root_card import (
    ROOT_POOLS,
)
from georeset_corpus_assessment.scoring import top_languages
from georeset_corpus_assessment.search import GpuNearest
from georeset_corpus_assessment.translated_card import (
    splice,
)

app = typer.Typer()


@app.command("knn-vectors", help="Keep the pool's vectors")
def _knn_vectors(root: Root) -> None:  # pragma: no cover
    """Keep the corpus vectors of the pool's texts, from one copy of their folder."""
    pool = knn_pool(root, ["id", "text"])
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


@app.command("sample-shapes", help="Keep the polygons of the sample, for its map (CPU)")
def _sample_shapes(root: Root) -> None:  # pragma: no cover
    wanted = pl.read_parquet(root / "order.parquet")["polygon_id"].unique()
    kept = [
        kept_rows(name, settings.SOURCE_DATASET_REVISION, "polygon_id", wanted)
        for name in source_files("polygons/shapes/")
    ]
    shapes = pl.concat(kept).select("polygon_id", "geometry")
    shapes.write_parquet(root / SHAPES_FILE)
    say(f"shapes {shapes.height:,} of {wanted.len():,} polygons")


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

    pool = knn_pool(root, ["id", "text"])
    stored = root / "vectors.parquet"
    vectors = pl.read_parquet(stored) if stored.exists() else pl.DataFrame(schema={"id": pl.String})
    filled, record = embed_missing(pool, vectors, VllmEncoder(model_dir, max_tokens))
    temporary = stored.with_suffix(".tmp.parquet")
    filled.write_parquet(temporary)
    temporary.replace(stored)
    write_atomic(root / "embedded.json", json.dumps(record, indent=1))
    print(record)  # noqa: T201


def neighbour_sets(root: Path, legend: Legend, *, located: bool = False) -> Sets:  # pragma: no cover
    """Return the root's split; ``located``: each text's vector is its place, not its words."""
    pool = knn_pool(root)
    parents = with_parent(pool)["parent"].to_list()
    return build_sets(
        pool,
        pl.read_parquet(root / "order.parquet"),
        sphere_vectors(pool) if located else read_vectors(root),
        legend=legend,
        area=choose_test_area(parents, settings.SEED, TEST_SHARE),
        by_text=not located,
    )


def _write(
    folder: Path, tables: dict[str, pl.DataFrame], summary: dict[str, Any]
) -> None:  # pragma: no cover
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, tables["metrics"], sep="\n")  # noqa: T201


@app.command("knn", help="Run the KNN evaluation on one GPU")
def _knn(root: Root) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    sets = neighbour_sets(root, legend)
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
    report = run_places(neighbour_sets(root, legend), legend=legend, nearest=GpuNearest())
    tables = {"predictions": report.predictions, "metrics": report.metrics}
    _write(root / PLACES_DIR, tables, report.summary)


@app.command("knn-geo", help="Run and publish the location-only nearest neighbours of one root (CPU)")
def _knn_geo(
    root: Root,
    pool: Annotated[
        str, choice(ROOT_POOLS, "--pool", help_text="The pool folder the root's run was published as")
    ],
) -> None:  # pragma: no cover
    # The pool is named, not read from the root: early roots record folder names of an earlier layout.
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    # Photos are their own places: only sentence pools have a place test.
    written = run_located(
        neighbour_sets(root, legend, located=True), legend, root, places="/sentences/" in pool
    )
    # Each root commits its own folders, so jobs on several roots do not conflict.
    uploads = [
        CommitOperationAdd(f"{pool}/{path.relative_to(root).as_posix()}", str(path)) for path in written
    ]
    commit_to_hub(uploads, f"Location-only nearest neighbours of {pool}")


@app.command(
    "location-card", help="Compare the location-only baseline with the text and add it to the root card"
)
def _location_card(snapshot: Snapshot) -> None:  # pragma: no cover
    head = snapshot_head(snapshot, location_inputs(ROOT_POOLS))
    pools, written = compare_pools(snapshot, ROOT_POOLS, load_legends(snapshot))
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    card = splice(readme, location_section(pools), location_configs(pools))
    commit_to_hub(
        [*uploads_of(written, snapshot), *comparison_operations(card)],
        "Add the location-only baseline and its gaps to the root card",
        parent=head,
    )
