"""The noise-filter audit: every pool scored and searched again without each filter's sentences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
)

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
from georeset_corpus_assessment.cli.files import published_record
from georeset_corpus_assessment.cli.hub_io import (
    commit_to_hub,
    hub_token,
    load_legends,
    snapshot_head,
    uploads_of,
)
from georeset_corpus_assessment.cli.neighbours import neighbour_sets
from georeset_corpus_assessment.cli.options import Root, Snapshot, choice
from georeset_corpus_assessment.cli.published import PHOTO_POOLS
from georeset_corpus_assessment.comparison import best_k
from georeset_corpus_assessment.comparison.splicing import splice_section
from georeset_corpus_assessment.legend import load_legend
from georeset_corpus_assessment.photo_flags import photo_flags, report, score_pool
from georeset_corpus_assessment.photo_flags_card import RESULTS as PHOTO_FLAGS_RESULTS
from georeset_corpus_assessment.photo_flags_card import photo_flags_section
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PREDICTIONS,
    comparison_operations,
)
from georeset_corpus_assessment.search import GpuNearest
from georeset_corpus_assessment.translated_card import (
    splice,
)

app = typer.Typer()


@app.command(
    "ablate-filters", help="Score every sentence pool without each noise filter's sentences, one commit"
)
def _ablate_filters(snapshot: Snapshot) -> None:  # pragma: no cover
    # One download of the pools' answers and of the corpus, then one commit.
    head = snapshot_head(snapshot, [f"{pool}/{path}" for pool in FILTER_POOLS for path in RESCORE_INPUTS])
    flags = read_flags()
    legends = load_legends(snapshot)
    written = [
        path
        for pool in FILTER_POOLS
        for path in rescore_pool(
            snapshot / pool, pool, flags, legends[published_record(snapshot / pool).task]
        )
    ]
    commit_to_hub(
        uploads_of(written, snapshot),
        "Score each sentence pool without each noise filter's sentences",
        parent=head,
    )


@app.command(
    "ablate-knn", help="Search the nearest neighbours again without each noise filter's sentences (GPU)"
)
def _ablate_knn(
    root: Root,
    pool: Annotated[
        str, choice(FILTER_POOLS, "--pool", help_text="The pool folder the root's run was published as")
    ],
) -> None:  # pragma: no cover
    # The pool is named, not read from the root: early roots record folder names of an earlier layout.
    legend = load_legend(pl.read_parquet(root / "legend.parquet"))
    # The k of the published search, as in the rescoring: the job's node root holds no knn/.
    k = best_k(pl.read_parquet(hub.download(settings.RESULTS_DATASET, f"{pool}/{KNN_METRICS}")))
    table = rerun(neighbour_sets(root, legend), read_flags(), legend, nearest=GpuNearest(), k=k)
    path = root / FILTERS_RERUN
    path.parent.mkdir(parents=True, exist_ok=True)
    table.select(pl.lit(pool).alias("pool"), pl.all()).write_parquet(path)
    typer.echo(table.filter(pl.col("level") == 1, pl.col("metric") == "macro_f1"))
    # Each root commits its own file, so jobs on several roots do not conflict.
    commit_to_hub(
        [CommitOperationAdd(f"{pool}/{FILTERS_RERUN}", str(path))],
        f"Search {pool} again without each noise filter",
    )


@app.command("ablation-card", help="Put the noise-filter audit into the root card, one commit")
def _ablation_card(snapshot: Snapshot) -> None:  # pragma: no cover
    head = snapshot_head(snapshot, ["README.md", *(f"{pool}/{FILTERS_DIR}/*" for pool in FILTER_POOLS)])
    files = HfApi(token=hub_token()).list_repo_files(
        settings.RESULTS_DATASET, repo_type="dataset", revision=head
    )
    pools = {name: tables for name in FILTER_POOLS if (tables := read_pool_filters(snapshot / name))}
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    card = splice(readme, filters_section(pools), filters_configs(files))
    commit_to_hub(comparison_operations(card), "Add the noise-filter audit to the root card", parent=head)


@app.command(
    "photo-flags",
    help="Score the photo evals on the photos dataset's flags (360° and location flags) into one JSON",
)
def _photo_flags(
    snapshot: Snapshot,
    out: Annotated[
        Path, typer.Option(help="The JSON to write, then put into the root card with photo-flags-card")
    ],
    revision: Annotated[
        str | None, typer.Option(help="Revision of the Assessment dataset (default: head)")
    ] = None,
    photos_revision: Annotated[
        str | None, typer.Option(help="Revision of the photos dataset (default: head)")
    ] = None,
) -> None:  # pragma: no cover
    # One download of each dataset's files, at a revision the JSON records.
    api = HfApi(token=hub_token())
    revisions = {
        "assessment_revision": api.dataset_info(settings.RESULTS_DATASET, revision=revision).sha,
        "photos_revision": api.dataset_info(settings.PHOTO_DATASET, revision=photos_revision).sha,
    }
    paths = [f"{pool}/{name}" for pool in PHOTO_POOLS for name in (PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}")]
    hub.snapshot(
        settings.RESULTS_DATASET, paths, revision=revisions["assessment_revision"], local_dir=snapshot
    )
    photos = hub.snapshot(
        settings.PHOTO_DATASET,
        ["flags/*"],
        revision=revisions["photos_revision"],
        local_dir=snapshot / "photos",
    )
    flags = photo_flags(pl.read_parquet(photos / "flags/*/*.parquet"))
    legends = load_legends(snapshot)
    pools, ids = {}, []
    for pool in PHOTO_POOLS:
        task, _, captioner = pool.split("/")
        llm = pl.read_parquet(snapshot / pool / PREDICTIONS)
        knn = pl.read_parquet(snapshot / pool / KNN_DIR / PREDICTIONS)
        pools[task, captioner] = score_pool(llm, knn, flags, legends[task])
        ids.append(llm["id"])
        typer.echo(f"{pool}: scored")
    result = {**revisions, **report(pools, pl.concat(ids), flags)}
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out}")


@app.command(
    "photo-flags-card",
    help="Put the photo evals by the photos dataset's flags into the root card, as a pull request",
)
def _photo_flags_card(
    snapshot: Snapshot,
    results: Annotated[Path, typer.Option(help="The JSON that photo-flags wrote")],
) -> None:  # pragma: no cover
    head = snapshot_head(snapshot, ["README.md"])
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    card = splice_section(readme, photo_flags_section(json.loads(results.read_text(encoding="utf-8"))))
    operations = [*comparison_operations(card), CommitOperationAdd(PHOTO_FLAGS_RESULTS, str(results))]
    url = commit_to_hub(operations, "Add the photo evals by the photos dataset's flags", parent=head, pr=True)
    typer.echo(url)
