"""``georeset`` command line: each step is resumable, ``run`` chains them all."""

import enum
import json
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from georeset import (
    embedding,
    explorer,
    extract,
    geofabrik,
    harmonise,
    hub,
    leftovers,
    lengths,
    multipolygons,
    next_release,
    pca,
    rebuild,
    regroup,
    reshard,
    texts,
    translation_drop,
)
from georeset.bucket import Bucket
from georeset.build import pipeline, stage
from georeset.build.release import REPO
from georeset.label import attach, repair
from georeset.label import config as label_config
from georeset.label import jobs as labelling
from georeset.publish import report
from georeset.sources import description, extracts, website, wiki
from georeset.translate import fill, recheck
from georeset.translate import jobs as translation

SOURCES = (website.SOURCE, description.SOURCE, wiki.SOURCE)

app = typer.Typer(no_args_is_help=True, add_completion=False)
Work = Annotated[Path, typer.Option(help="Scratch directory for staged data.")]
Out = Annotated[Path, typer.Option(help="Directory holding the publishable dataset.")]
Workers = Annotated[int, typer.Option(help="Parallel memory-heavy jobs.")]
Downloads = Annotated[int, typer.Option(help="Parallel downloads.")]
Regions = Annotated[list[str] | None, typer.Option("--region", help="Geofabrik stems; default: all.")]


def _echo_card(work: Path, out: Path, repo: str = REPO) -> None:
    """Write the dataset card of ``out`` for ``repo``, and print its path."""
    typer.echo(report.build_card(pipeline.Layout(work, out), repo))


def _stems(regions: list[str] | None) -> list[str]:
    if regions:
        return regions
    available = stage.hub.list_files(REPO, stage.hub.revision(REPO))
    return sorted(Path(p).stem for p in available if p.startswith(wiki.SOURCE.path("polygons/")))


@app.command("stage")
def stage_cmd(
    work: Work = Path("work"), workers: Workers = 3, downloads: Downloads = 12, region: Regions = None
) -> None:
    """Download and convert every (source, region) to staged tables."""
    stage.stage(stage.tasks(SOURCES, _stems(region)), work, downloads, workers)


@app.command()
def meta(work: Work = Path("work"), out: Out = Path("out")) -> None:
    """Pick one row per polygon and one copy per document."""
    pipeline.build_meta(pipeline.Layout(work, out))


@app.command()
def rows(work: Work = Path("work"), out: Out = Path("out"), workers: Workers = 3) -> None:
    """Build final rows for every staged region."""
    layout = pipeline.Layout(work, out)
    jobs = [lambda s=s: pipeline.build_rows(layout, s) for s in sorted(layout.stage.glob("*/*"))]
    pipeline.run_parallel(jobs, workers)


@app.command()
def shards(work: Work = Path("work"), out: Out = Path("out"), workers: Workers = 3) -> None:
    """Sort and write the final parquet shards."""
    pipeline.build_shards(pipeline.Layout(work, out), workers)


@app.command("card")
def card_cmd(work: Work = Path("work"), out: Out = Path("out"), repo: str = REPO) -> None:
    """Compute stats and figures, write README.md."""
    _echo_card(work, out, repo)


@app.command()
def publish(
    out: Out = Path("out"),
    repo: str = REPO,
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = False,
) -> None:
    """Upload the dataset to the Hugging Face Hub."""
    typer.echo(hub.publish(out, repo, private=private))


@app.command()
def run(
    work: Work = Path("work"),
    out: Out = Path("out"),
    workers: Workers = 3,
    downloads: Downloads = 12,
    region: Regions = None,
    publish_: Annotated[bool, typer.Option("--publish", help="Upload when done.")] = False,
) -> None:
    """Every step, from download to the dataset card, then optionally publish."""
    stage_cmd(work, workers, downloads, region)
    meta(work, out)
    rows(work, out, workers)
    shards(work, out, workers)
    card_cmd(work, out)
    if publish_:
        publish(out)


Scratch = Annotated[Path, typer.Option(help="Node-local scratch directory.")]


Release = Annotated[
    int, typer.Option(help="The dataset pull request of the next release (its rows to fill).")
]


@app.command("translate-plan")
def translate_plan(
    scratch: Scratch = Path("/tmp/georeset-plan"),
    workers: Workers = 8,
    unit: Annotated[list[str] | None, typer.Option(help="Plan only this unit (repeatable).")] = None,
    pr: Annotated[int | None, typer.Option(help="Plan this pull request's untranslated rows.")] = None,
) -> None:
    """Route every row of the release and upload the texts to translate to the bucket (CPU job)."""
    translation.plan_all(scratch, workers, unit, hub.pull_request_revision(REPO, pr) if pr else None)


@app.command("translate-fill")
def translate_fill(
    pr: Release,
    out: Out = Path("/tmp/georeset-out"),
    scratch: Scratch = Path("/tmp/georeset-assemble"),
) -> None:
    """Fill the translations of the pull request's untranslated rows and commit their files (CPU job)."""
    typer.echo(f"{fill.fill_all(pr, Bucket(), out, scratch)} files filled")


@app.command("translate-recheck")
def translate_recheck(scratch: Scratch = Path("/tmp/georeset-recheck"), workers: Workers = 8) -> None:
    """Check every NLLB translation's language again with GlotLID v3; commit changes to a PR (CPU job)."""
    typer.echo(recheck.recheck_all(scratch, workers))


@app.command("translate-pending")
def translate_pending() -> None:
    """Work items for the GPU dispatcher (georeset_common.dispatch): the work shards left in the bucket."""
    typer.echo(translation.pending(Bucket()))


@app.command("translate-work")
def translate_work(
    scratch: Scratch = Path("/tmp/georeset-translate"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    minutes: Annotated[float, typer.Option(help="Time budget: no shard starts that may not end in it.")] = 50,
) -> None:
    """Translate work shards on this node's GPU until the time budget runs out (GPU job)."""
    typer.echo(f"{translation.translate(scratch, offset, minutes * 60)} shards translated")


@app.command("translate-assemble")
def translate_assemble(
    work: Work = Path("/tmp/georeset-work"),
    out: Out = Path("/tmp/georeset-out"),
    scratch: Scratch = Path("/tmp/georeset-assemble"),
) -> None:
    """Copy the release, add the translation columns, write the card, open a pull request (CPU job)."""
    translation.assemble_all(out, work, scratch)
    _echo_card(work, out)
    typer.echo(translation.propose(out))


@app.command("translate-upload-model")
def translate_upload_model(folder: Path) -> None:
    """Upload NLLB converted for CTranslate2 to the bucket (``scripts/g5k/convert_model.sh``)."""
    translation.upload_model(folder, Bucket())


@app.command("translate-finalize")
def translate_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the translations' pull request, tag v1.1, delete the bucket."""
    next_release.finalize(pr, translation.NEXT_RELEASE, Bucket())


VectorFolder = enum.StrEnum("VectorFolder", {folder: folder for folder in embedding.FOLDERS})
VectorFolders = Annotated[
    list[VectorFolder] | None,
    typer.Option("--folder", help="A vector folder to work on (repeat for several); default: both."),
]


def _folders(folders: list[VectorFolder] | None) -> tuple[str, ...]:
    """The vector folders named, as strings; all of them when none is."""
    return tuple(map(str, folders)) if folders else embedding.FOLDERS


@app.command("embed-plan")
def embed_plan(
    pr: Release, scratch: Scratch = Path("/tmp/georeset-embed-plan"), folders: VectorFolders = None
) -> None:
    """Queue the relevant texts with no vector and record the vectors no text needs (CPU job)."""
    plan = embedding.plan(pr, scratch, Bucket(embedding.BUCKET), _folders(folders))
    typer.echo(json.dumps(plan, indent=2))


@app.command("embed-pending")
def embed_pending() -> None:
    """Work items for the GPU dispatcher (georeset_common.dispatch): the work shards left in the bucket."""
    typer.echo(embedding.pending(Bucket(embedding.BUCKET)))


@app.command("embed-work")
def embed_work(
    scratch: Scratch = Path("/tmp/georeset-embed"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    minutes: Annotated[float, typer.Option(help="Time budget: no shard starts that may not end in it.")] = 50,
) -> None:
    """Embed work shards on this node's GPU until the time budget runs out (GPU job)."""
    typer.echo(f"{embedding.work(scratch, offset, minutes * 60)} shards embedded")


@app.command("embed-fill")
def embed_fill(
    pr: Release, scratch: Scratch = Path("/tmp/georeset-embed-fill"), folders: VectorFolders = None
) -> None:
    """Commit each vector folder of the pull request with its new vectors in, its orphans out (CPU job)."""
    embedding.fill(pr, scratch, Bucket(embedding.BUCKET), _folders(folders))


@app.command("translation-drop-keys")
def translation_drop_keys(
    revision: Annotated[str, typer.Option(help="The release whose data files are read, e.g. v2.5.")],
    out: Annotated[Path, typer.Option(help="Where the keys to drop are written.")] = Path("dropped.parquet"),
) -> None:
    """Find the English keys whose every translation is flagged (CPU job)."""
    found = translation_drop.keys(hub.HubRemote(REPO, revision), out)
    typer.echo(f"{found} keys to drop")


@app.command("translation-drop-rewrite")
def translation_drop_rewrite(
    pr: Annotated[int, typer.Option(help="The dataset pull request the rewritten files go to.")],
    keys: Annotated[Path, typer.Option(help="The keys to drop, from translation-drop-keys.")] = Path(
        "dropped.parquet"
    ),
    scratch: Scratch = Path("/tmp/georeset-drop"),
) -> None:
    """Commit the pull request's embeddings_en files without the dropped keys (CPU job)."""
    remote = hub.HubRemote(REPO, f"refs/pr/{pr}")
    changed = translation_drop.rewrite(pr, remote, translation_drop.read_dropped(keys), scratch)
    typer.echo(f"{changed} files rewritten")


@app.command("pca-compute")
def pca_compute(
    pr: Release,
    scratch: Scratch = Path("/tmp/georeset-pca"),
    work: Work = Path("/tmp/georeset-pca-work"),
) -> None:
    """PCA of the pull request's relevant sentences, multilingual and English (CPU job).

    English covers the original and the translated sentences; the outputs go to the bucket.
    """
    pca.compute(pr, scratch, work, Bucket(pca.BUCKET))


@app.command("pca-propose")
def pca_propose(
    out: Out = Path("/tmp/georeset-pca-out"),
    work: Work = Path("/tmp/georeset-pca-work"),
) -> None:
    """The card with the two maps, and a pull request with only the figures and the card (CPU job)."""
    typer.echo(pca.propose(out, work, Bucket(pca.BUCKET)))


@app.command("card-render")
def card_render(
    pr: Release,
    out: Out = Path("/tmp/georeset-card-out"),
    work: Work = Path("/tmp/georeset-card-work"),
) -> None:
    """Render the card of a release's pull request, with the two maps, and commit it there (CPU job)."""
    pca.render(pr, out, work, Bucket(pca.BUCKET))


LabelBucket = Annotated[str, typer.Option(help="Private bucket of one labelling check.")]


@app.command("label-plan")
def label_plan(
    bucket: LabelBucket,
    scratch: Scratch = Path("/tmp/georeset-label"),
    sample: Annotated[int, typer.Option(help="Rows to label: half relevant, half not.")] = 48,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
) -> None:
    """Sample corpus rows and upload their tokenized prompts to the bucket (CPU job)."""
    labelling.plan_corpus(Bucket(bucket), scratch, sample, seed)


@app.command("label-work")
def label_work(bucket: LabelBucket, scratch: Scratch = Path("/tmp/georeset-label")) -> None:
    """Label the sampled texts on this node's GPU and upload the generations (GPU job)."""
    labelling.work_on_gpu(Bucket(bucket), scratch)


@app.command("label-report")
def label_report(bucket: LabelBucket, scratch: Scratch = Path("/tmp/georeset-label")) -> None:
    """Compare the sampled rows' decisions with their existing labels."""
    typer.echo(json.dumps(labelling.report(Bucket(bucket), scratch), indent=2))


@app.command("label-remove")
def label_remove(bucket: LabelBucket) -> None:
    """Delete the labelling check's bucket."""
    labelling.remove(Bucket(bucket))


RepairRound = Annotated[str, typer.Option("--round", help="The round to run: gemma4 or lfm25.")]


@app.command("repair-open")
def repair_open() -> None:
    """Open the pull request the repair shards stage their results in, and print its number."""
    typer.echo(hub.open_pull_request(REPO, "Label repair: staging, not to be merged"))


@app.command("repair-shard")
def repair_shard(
    pr: Annotated[int, typer.Option(help="The staging pull request (repair-open).")],
    index: Annotated[int, typer.Option(help="This shard.")],
    count: Annotated[int, typer.Option(help="Shards in all.")],
    round_: RepairRound,
    scratch: Scratch = Path("/tmp/georeset-repair"),
) -> None:
    """Label one shard of LFM2.5's failed texts in one round on this node's GPU, and stage it (GPU job)."""
    repair.shard(round_, index, count, pr, scratch)


@app.command("repair-benchmark")
def repair_benchmark(
    modes: Annotated[list[str], typer.Option("--mode", help="lfm25, gemma4 or gemma4-direct.")],
    cut_only: Annotated[bool, typer.Option(help="Only the items LFM2.5's benchmark run cut off.")] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first items by hash (speed canary).")] = None,
    max_running_requests: Annotated[
        int, typer.Option(help="Requests at once (speed canary); 0: SGLang's own.")
    ] = label_config.MAX_RUNNING_REQUESTS,
    draft: Annotated[bool, typer.Option(help="Gemma's multi-token-prediction draft (speed canary).")] = False,
    scratch: Scratch = Path("/tmp/georeset-repair-benchmark"),
) -> None:
    """Score each mode on the benchmark's labels before any repair run, and time it (GPU job)."""
    running = max_running_requests or None
    report = repair.benchmark(modes, scratch, cut_only=cut_only, limit=limit, running=running, draft=draft)
    typer.echo(json.dumps(report, indent=2))


@app.command("leftovers-plan")
def leftovers_plan(
    pr: Annotated[int, typer.Option(help="The staging pull request (repair-open).")],
    scratch: Scratch = Path("/tmp/georeset-leftovers"),
) -> None:
    """Make v4.0's new rows, edits and texts to label from the release, and stage them (GPU job)."""
    leftovers.plan(pr, scratch)


@app.command("leftovers-shard")
def leftovers_shard(
    pr: Annotated[int, typer.Option(help="The staging pull request (repair-open).")],
    index: Annotated[int, typer.Option(help="This shard.")],
    count: Annotated[int, typer.Option(help="Shards in all.")],
    round_: RepairRound,
    scratch: Scratch = Path("/tmp/georeset-leftovers"),
) -> None:
    """Label one shard of the staged texts in one round on this node's GPU, and stage it (GPU job)."""
    leftovers.shard(round_, index, count, pr, scratch)


@app.command("repair-residual")
def repair_residual(
    pr: Annotated[int, typer.Option(help="The staging pull request (repair-open).")],
    rounds: Annotated[list[str], typer.Option("--round", help="A round to finish (gemma4, lfm25).")],
    index: Annotated[int, typer.Option(help="This shard.")] = 0,
    count: Annotated[int, typer.Option(help="Shards in all.")] = 1,
    scratch: Scratch = Path("/tmp/georeset-repair-residual"),
) -> None:
    """Label again what no staged shard decided, in each round given; stage it (GPU job, after the shards)."""
    repair.residual(pr, rounds, index, count, scratch)


@app.command("explorer-build")
def explorer_build(
    release: Annotated[str, typer.Option(help="Tag or commit of the corpus release to explore.")] = "v2.3",
    scratch: Scratch = Path("/tmp/georeset-explorer"),
    out: Out = Path("space/data"),
    target: Annotated[int, typer.Option(help="Sentences in the sample.")] = explorer.SAMPLE,
) -> None:
    """Download a release and write the explorer Space's data: cells, sample, index, manifest (CPU job)."""
    revision = hub.revision_of(REPO, release)
    patterns = [
        "data/*",
        "embeddings/*",
        "embeddings_en/*",
        f"{attach.folder(attach.CURRENT)}/decisions.parquet",
    ]
    hub.snapshot(REPO, revision, scratch, patterns)
    typer.echo(json.dumps(explorer.build(scratch, out, revision, target), indent=1))


@app.command("explorer-publish")
def explorer_publish(
    data: Annotated[
        Path | None, typer.Option(help="The data written by explorer-build; without it, only the app goes.")
    ] = None,
    app_dir: Annotated[Path, typer.Option("--app", help="The Space's code.")] = Path("space"),
    pr: Annotated[
        bool, typer.Option(help="Send the data as a pull request on the dataset, and not the app yet.")
    ] = False,
) -> None:
    """Upload the explorer's data to its dataset, if given, and the app to its Space.

    With ``--pr``, the data goes as a pull request for the dataset's owner to review. The Space keeps its
    code, which reads the merged data, until it is merged: then run this again without ``--data``.
    """
    if data is not None:
        typer.echo(explorer.publish_data(data, pr=pr))
    if pr:
        typer.echo("Once it is merged, send the app: georeset explorer-publish")
        return
    typer.echo(explorer.publish_app(app_dir))


@app.command("reshard")
def reshard_cmd(
    folder: Annotated[str, typer.Option(help="The dataset folder to reshard, e.g. embeddings.")],
    target_mb: Annotated[int, typer.Option(help="Target size of each file, in MB.")] = 300,
    work: Work = Path("/tmp/georeset-reshard"),
) -> None:
    """Rewrite one folder as train-NNNNN-of-MMMMM files of about --target-mb, in one commit (CPU job)."""
    for name in reshard.run(REPO, folder, work, target_mb * 10**6):
        typer.echo(name)


@app.command("regroup")
def regroup_cmd(
    folder: Annotated[str, typer.Option(help="The vector folder to rewrite, e.g. embeddings.")],
    pr: Annotated[int, typer.Option(help="The open Hub pull request to commit to.")],
    work: Work = Path("/tmp/georeset-regroup"),
) -> None:
    """Rewrite one vector folder in row groups the Hub viewer can read, into a Hub pull request (CPU job)."""
    for name in regroup.run(REPO, folder, work, pr=pr):
        typer.echo(name)


@app.command("multipolygons")
def multipolygons_cmd(work: Work = Path("/tmp/georeset-multipolygons")) -> None:
    """Rewrite polygons/shapes as MultiPolygons in small row groups, into a new Hub pull request (CPU job)."""
    typer.echo(multipolygons.run(REPO, work))


@app.command("geofabrik-fetch")
def geofabrik_fetch(
    out: Annotated[Path, typer.Option(help="Directory to download into.")],
    region: Regions = None,
) -> None:
    """Download the Geofabrik extracts the Corpus was built from, each checked against its SHA-256."""
    for path in geofabrik.fetch(out, region or ()):
        typer.echo(path)


@app.command("geofabrik-index")
def geofabrik_index(
    pbf: Annotated[Path, typer.Option(help="The directory geofabrik-fetch wrote.")],
    manifests: Annotated[
        Path, typer.Option(help="The Corpus's provenance/sources/description/manifests/ directory.")
    ],
    out: Annotated[Path, typer.Option(help="The CSV to write.")] = Path(geofabrik.INDEX),
) -> None:
    """Write the extracts dataset's index: each extract's header, size, SHA-256, polygons (needs osmium)."""
    index = geofabrik.index(pbf.glob("*.osm.pbf"), manifests)
    index.write_csv(out)
    typer.echo(f"{index.height} extracts")


@app.command("geofabrik-count")
def geofabrik_count(
    out: Annotated[Path, typer.Option(help="Directory of the per-extract cell files.")],
    shard: Annotated[int, typer.Option(help="This job's share of the extracts, from 0.")] = 0,
    shards: Annotated[int, typer.Option(help="Number of shares.")] = 1,
    work: Work = Path("/tmp/georeset-geofabrik"),
) -> None:
    """Write the H3 cell of every polygon of a share of the Geofabrik extracts (CPU job, needs osmium)."""
    geofabrik.count_regions(geofabrik.stems(shard, shards), out, work)


@app.command("geofabrik-map")
def geofabrik_map(
    cells: Annotated[Path, typer.Option(help="The directory geofabrik-count wrote.")],
    out: Annotated[Path, typer.Option(help="The PNG to write.")] = Path("polygons_map.png"),
) -> None:
    """Draw the polygons of every Geofabrik extract per H3 cell, each OSM object once."""
    typer.echo(f"{geofabrik.draw(cells, out):,} polygons")


@app.command("extract")
def extract_polygons(
    source: Annotated[extract.Source, typer.Option(help="The upstream dataset whose selection to apply.")],
    pbf: Annotated[Path, typer.Argument(help="A Geofabrik extract (.osm.pbf).")],
    out: Annotated[Path, typer.Argument(help="The Parquet file of the kept polygons.")],
) -> None:
    """Write the polygons of an extract that one upstream dataset kept (needs osmium)."""
    typer.echo(f"{extract.extract(pbf, source, out):,} {source} polygons")


@app.command("sources-extracts")
def sources_extracts(
    out: Annotated[Path, typer.Option(help="The CSV to write (sources/extracts.csv in the Corpus).")],
    ref: Annotated[str, typer.Option(help="Branch, tag or commit of the Corpus to read.")] = "main",
    work: Work = Path("/tmp/georeset-sources-extracts"),
) -> None:
    """Write one record per source and Geofabrik extract, from the three sources' own manifests."""
    patterns = [f"{extracts.DESCRIPTION}/*", extracts.WEBSITE, extracts.WIKI]
    hub.snapshot(REPO, hub.revision_of(REPO, ref), work / "corpus", patterns)
    index = geofabrik.INDEX
    hub.snapshot(
        geofabrik.EXTRACTS, hub.revision_of(geofabrik.EXTRACTS, geofabrik.EXTRACTS_REVISION), work, [index]
    )
    table = extracts.write(work / "corpus", work / index, out)
    typer.echo(f"{table.height:,} records to {out}")


@app.command("texts-open")
def texts_open() -> None:
    """Open the pull request that stages texts/ (v5.0), and print its number."""
    typer.echo(hub.open_pull_request(REPO, "v5.0: texts/, repacked from sources/ (staging)"))


@app.command("texts-repack")
def texts_repack(
    table: Annotated[str, typer.Option(help=f"One of: {', '.join(texts.TABLES)}.")],
    pr: Annotated[int, typer.Option(help="The staging pull request (texts-open).")],
    ref: Annotated[str, typer.Option(help="Tag or commit of the Corpus whose sources/ to read.")] = "v4.0.2",
    work: Work = Path("/tmp/georeset-texts"),
) -> None:
    """Repack one table of sources/ into texts/, check nothing was lost, and add it to the pull request."""
    manifest = texts.publish(texts.TABLES[table], ref, pr, work)
    typer.echo(f"{table}: {manifest.rows_in:,} rows in, {manifest.rows_out:,} out, nothing lost")


@app.command("text-lengths")
def text_lengths(
    revision: Annotated[
        str, typer.Option(help="Tag, commit or refs/pr/N of the Corpus whose texts/ to read.")
    ],
    out: Annotated[Path, typer.Option(help="The JSON file to write.")] = Path("text-lengths.json"),
    work: Work = Path("/tmp/georeset-text-lengths"),
) -> None:
    """Length of each source's text at the language-identification stage, from texts/."""
    typer.echo(f"wrote {lengths.main(revision, out, work)}")


@app.command("texts-inventory")
def texts_inventory(
    files: Annotated[Path, typer.Argument(help="A CSV listing of sources/ with path and size columns.")],
) -> None:
    """Where every file of sources/ goes in v5.0: files and bytes per fate."""
    typer.echo(texts.inventory(pl.read_csv(files)))


@app.command("texts-provenance")
def texts_provenance(
    pr: Annotated[int, typer.Option(help="The staging pull request holding texts/.")],
    files: Annotated[Path, typer.Argument(help="The CSV listing of sources/ (path, size, sha256, ...).")],
) -> None:
    """Keep the provenance files of sources/ under provenance/sources/, with the listing as files.csv."""
    typer.echo(f"{texts.keep_provenance(pr, files)} files copied to provenance/sources/")


@app.command("texts-partitions")
def texts_partitions(
    pr: Annotated[int, typer.Option(help="The staging pull request holding texts/.")],
    ref: Annotated[str, typer.Option(help="Tag or commit of the Corpus whose sources/ to read.")] = "v4.0.2",
    work: Work = Path("/tmp/georeset-texts-partitions"),
) -> None:
    """Check that sources/wiki/language_splits holds nothing texts/ lacks; exit 1 if it does."""
    results = texts.check_partitions(pr, ref, work)
    for result in results:
        typer.echo(
            f"{result.configuration}: {result.rows:,} rows, {result.missing:,} missing, extra {result.extra}"
        )
    if not all(result.derived for result in results):
        raise typer.Exit(1)


@app.command("harmonise")
def harmonise_cmd(
    pr: Annotated[int, typer.Option(help="The v5.0 pull request (texts-open).")],
    work: Work = Path("/tmp/georeset-harmonise"),
) -> None:
    """One-off: label rounds to their alias folders, provenance footers on vectors and labels (v5.0, #273)."""
    typer.echo(json.dumps(harmonise.run(pr, work)))


@app.command("rebuild")
def rebuild_cmd(
    pr: Annotated[int, typer.Option(help="The v5.0 pull request holding texts/ (texts-open).")],
    work: Work = Path("/tmp/georeset-rebuild"),
    workers: Workers = 8,
) -> None:
    """Build v5.0's data/ and polygons/shapes/ from the Geofabrik extracts and texts/, in the pull request."""
    report = rebuild.run(pr, work, workers)
    typer.echo(json.dumps(report, indent=2, default=str))
