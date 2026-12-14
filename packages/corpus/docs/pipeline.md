# Pipeline

Code layout:

```
georeset/
  cli.py        command line
  hub.py        Hugging Face Hub I/O
  normalize/    languages, regions, OSM helpers (pure)
  sources/      one adapter per source dataset (mirrored in the corpus's sources/) + shared base
  build/        stage, assemble, pipeline, write; release (fetch a published release)
  publish/      stats, geo (map maths), figures (matplotlib), card rendering, stac, report
```

```
sources/ ──stage──▶ work/stage/<source>/<region>/{polygons,links,sentences}.parquet
         ──meta───▶ work/meta/polygons.parquet, work/meta/docs/<region>.parquet
         ──rows───▶ work/rows/data/<source>/<language>/*.parquet, work/rows/unlabelled/
         ──shards─▶ out/data/<source>/<language>/train-*.parquet, out/unlabelled/, out/polygons/
         ──card───▶ out/README.md, out/assets/, out/stac/collection.json
```

## Stage

Each source adapter (`georeset.sources.website`, `.description`, `.wiki`) turns one region of one source dataset,
read from the corpus's `sources/<source>/` at one pinned revision, into three common tables:

* **polygons**: `polygon_id` (`way/123`), name, primary OSM tag, centroid, area, WKB MultiPolygon (GeoParquet).
* **links**: document → polygon. A document is a website URL, an OSM description, or a Wikipedia / Wikivoyage article.
* **sentences**: document, position, text, label, failure reason, language (normalized to `fra_Latn` style), URL.

Downloads run in parallel; conversions are capped to bound memory. Each region is written atomically and the download deleted.

## Meta

* Extracts overlap (`italy` and `centro`, `ukraine` and `russia-crimean-fed-district`, borders).
  Each polygon keeps the smallest extract containing it, and the best attributes (Wikipedia > website > description).
* A document staged in several regions is taken once, from its highest-priority region.
* Each document gets its sorted `polygon_ids`; the first one gives the row's region, location, name, tag and area.

## Rows and shards

Labelled sentences are rows of `data/`; `failed` and `skipped_unsplit` go to `unlabelled` with `status` and
`failure_reason`. The labels are not in `data/`: they live in the labelling round's sidecar (see Labelling rounds).
Partitions are sorted by region, then document and position, so region filters read few row groups.
Staged and intermediate files are deleted as soon as they are consumed.

## Labelling rounds

A round is one labelling of the corpus: a model, a draft, a prompt and the parser that reads its output.
Its name is the model slug and the prompt's sha256, e.g. `lfm25-dspark-p2fb4856`.

```
labels/rounds.json                         the registry: each round's configuration and code commits
labels/<round>/decisions.parquet           id, text_sha256, decision (yes / no / failed), failure, answer
labels/<round>/raw/train-*.parquet         text_sha256, raw_output, finish_reason, truncated, generated_tokens
labels/<round>/agreement.json              the parser's agreement with the round's decisions
labels/agreement.json                      the two rounds' agreement, where both decide
labels/<round>/embeddings/                 the relevant sentences' vectors
labels/<round>/embeddings_en/              the English translations' vectors, one per distinct text_en
```

Everything that depends on a round's relevant sentences lives in that round's folder, so a second round adds a
folder without touching the first. The label-free folders stay at the top: `data/`, `unlabelled/`, `polygons/` (shapes in
`polygons/shapes/`, EUNIS shares in `polygons/eunis/`, WorldCover shares in `polygons/worldcover/` from
the Assessment package's `georeset-assess label-corpus-worldcover`), `assets/`.

A row's label is its `decision` in a round, joined on `id`. The build works in 16 buckets (the first hex digit of
`text_sha256`) and publishes decisions as one file and generations in four shards.
Round 1 is the corpus's original labels, with their raw outputs from the three filter repositories.
`label.attach.corpus` gives any pipeline the rows with their relevant flag: the release's `landuse` column before v2.0, the current
round's `yes` decisions from v2.0 on.

Round 1 was built once (v2.0); the code that joined the corpus to the generations and migrated `data/` is kept
in git history at the tag `archive/round1-migration`.

A release never removes a round already on the Hub: `labels/` is added to, and the registry keeps every round.

### Repairing failed labels

`georeset.label.repair` gives every sentence of a release a decision from both rounds
([ADR 0004](adr/0004-repair-failed-labels.md)), each round in its benchmarked mode: Gemma as its round ran
(thinking), LFM2.5 not at all (its retries failed the benchmark). Each GPU job is one shard of one round: it reads `unlabelled/`
of the release, labels its share of LFM2.5's failed texts (for Gemma, also reads its share of Gemma's `raw/`
files again) and commits its result files to a staging pull request of the dataset
(`repair/<kind>/shard-NNNNN-of-MMMMM.parquet`). A shard already staged is skipped.

```bash
georeset repair-open                                   # the staging pull request's number
MODES="gemma4 gemma4-direct" bash scripts/g5k/repair_benchmark_job.sh  # GPU job: modes scored first
MODES=lfm25 CUT_ONLY=1 bash scripts/g5k/repair_benchmark_job.sh           # LFM2.5's sampled retry, on its cut items
MODES=gemma4 LIMIT=2000 RUNNING="64 128 256 0" [DRAFT=1] bash scripts/g5k/repair_benchmark_job.sh  # speed canary (#149)
ROUND=gemma4 PR=<n> COUNT=8 bash scripts/g5k/repair_submit.sh 0 3  # on each site's frontend, its shards
PR=<n> bash scripts/g5k/leftovers_plan_job.sh                      # GPU job: the rows, edits and texts v4.0 adds
ROUND=gemma4 PR=<n> COUNT=16 JOB=leftovers bash scripts/g5k/repair_submit.sh 0 3  # their shards, a slice per site
ROUND=gemma4 PR=<n> COUNT=16 JOB=repair_residual bash scripts/g5k/repair_submit.sh 0 15  # after the shards
```

v4.0 also adds what v3.0 left out (`georeset.leftovers`). `leftovers-plan` makes rows of the texts the splitter
left whole: each `osm_description` tag is one sentence, each readable website page is split with SaT, and Wikipedia
and Wikivoyage paragraphs are left out (their places nearly all have sentences from another edition). It strips the
edit link (`[ edit ]`, `[ edit | edit source ]`) that starts some Wikipedia and Wikivoyage sentences. It stages the
new rows, the edits and the distinct texts to label under `repair/leftovers/`, and `leftovers-shard --round` labels
its share of those texts in one round (`repair/<round>-leftovers/`).

`repair-residual` labels again, in each round given, the texts that no staged verdict decides (for Gemma, also
the sentences of `data/` whose stored output still fails). `repair-assemble`
(`georeset.repair_release`, a one-time migration from v3.x, kept in git history at
[`e515977`](https://github.com/NoeFlandre/GeoReSeT/blob/e5159772/packages/corpus/src/georeset/repair_release.py), the code that
built v4.0) then moved LFM2.5's failed rows and the new rows into `data/`, applied the edits,
deleted `unlabelled/`, gave each round's `decisions.parquet` a row per sentence and an `answer` column
(`reasoned` or `direct`), rewrote each round's `raw/` with one output per text in the same columns
(LFM2.5's `generated_tokens` and the last output of each text it failed on, from the per-source generations it was
first run in), parsed every output again for `agreement.json`, recorded each round's GPU-hours in `rounds.json` (first
to last output of each job, summed; null where unknown), and opened the release's pull request on the Hub. Since
v4.0, `labels/<round>/raw/` holds every output, so nothing reads those per-source generations any more.

### Translations and vectors of the release's new rows

The rows `repair-assemble` added or edited had no translation, and the vectors of the texts it edited or removed
no longer match a sentence. Both are filled in the release's pull request with the same models and settings as
the rest, on Grid'5000. The GPU jobs claim work shards from the bucket themselves, so any number of them
can run on any sites at once:

```bash
PR=<n> FOLDER=embeddings bash scripts/g5k/embed_plan_job.sh  # meanwhile: `embeddings` needs no translation
PR=<n> bash scripts/g5k/plan_job.sh               # CPU job: plan only the rows with no `translation`
MINUTES=330 bash scripts/g5k/translate_job.sh      # GPU jobs (6 h walltime), as many as free GPUs; convert_model.sh first
PR=<n> bash scripts/g5k/translate_fill_job.sh     # CPU job: rewrite the data files holding them, one commit
PR=<n> bash scripts/g5k/embed_plan_job.sh         # CPU job: the relevant texts with no vector, the vectors no text needs
MINUTES=330 bash scripts/g5k/embed_job.sh          # GPU jobs (6 h walltime), as many as free GPUs
PR=<n> bash scripts/g5k/embed_fill_job.sh         # CPU job: one commit per vector folder
PR=<n> bash scripts/g5k/card_render_job.sh        # CPU job, last: the card, its figures and the STAC Collection
```

`FOLDER=embeddings` runs the plan and the fill of that folder alone. Its texts need no translation, so its
vectors can be planned, embedded and committed while the translation runs; the last `embed_plan_job.sh` and
`embed_fill_job.sh` then do only `embeddings_en`, since a folder already planned is not planned again.

The GPU dispatcher (`configs/embed.toml`) asks `embed-pending` which work shards are still in the bucket, and
starts one `embed-work` job per free GPU until none is left.

`translate-fill` (`georeset.translate.fill`) gives the four columns to the rows with none and leaves every other
row and file as it was. `embed-plan` and `embed-fill` (`georeset.embedding`) keep one vector per distinct text of
the relevant sentences in `embeddings` (`text_sha256`) and of their NLLB translations in `embeddings_en`
(`text_en_sha256`). A sentence is relevant when LFM2.5 said yes, or, from v4.0, when it gave no usable answer
and Gemma said yes. The files holding vectors no text needs are rewritten without them, the other files are
renamed on the Hub (copied, nothing uploaded), and the new vectors go in new files.

### Checking the translations' language again

`wrong_language` in `translation_flags` is the one check that depends on the language identifier. It is GlotLID
v3 (`model_v3.bin` at a pinned revision), the model of the corpus's `language` labels and of the benchmark.
Up to v4.0 the code loaded the repo's `model.bin`, which became v4 on 2026-12-10, so v4.0's new and edited rows
were checked with v4 ([#248](https://github.com/NoeFlandre/GeoReSeT/issues/248)). `translate-recheck`
(`georeset.translate.recheck`) runs v3 on every NLLB translation of `data/` on `main`, sets `wrong_language`
again in its place, and commits the rewritten files to a new pull request; no other column changes:

```bash
bash scripts/g5k/translate_recheck_job.sh       # CPU job, 2 GB of RAM per worker; then card_render_job.sh on its PR
```

## The fetched text: `texts/`

From v5.0 the Corpus is built from the Geofabrik extracts and `texts/`, the one input the extracts cannot give
back: the website pages, the Wikipedia and Wikivoyage articles and Wikidata facts, the OSM descriptions with
what the language and sentence models said about them, and the links from an article to its polygons. Up to
v4.0.2 they sat in `sources/`, one file per extract, so text held by two overlapping extracts was stored twice.
v5.0 repacked each upstream table into `texts/` without losing a row (the code is at
[`3c9eaf7`](https://github.com/NoeFlandre/GeoReSeT/blob/3c9eaf704da070d9bdc524cc1fae0e444e0bc626/packages/corpus/src/georeset/texts.py); its
checks are in `provenance/texts/<table>.json` at the v5.0 tag).

`texts-tidy` (`georeset.texts`, v5.1) gives `texts/` one folder per source (`website`, `wikipedia`,
`wikivoyage`, `wikidata`, `osm`) and one row per key. It leaves out the sentence tables (slices of the sections,
and `data/` holds the sentences), the first LFM2.5 labels (`labels/lfm25` replaces them), the `extracts` column,
columns that copy another or are always empty, and a second fetch of a key (it keeps the page that loaded, the
newest article or fact, the longest section). It checks that every key keeps one row, unchanged on the columns
it keeps, then opens one pull request with `texts/README.md` (the job's log gives the counts). What
it leaves out stays at the v5.0 tag. `text-lengths` (`georeset.lengths`) measures each source's text at the
language-identification stage from `texts/`: an OSM description value, a website page, a Wikipedia or
Wikivoyage article and section (characters, words, percentiles and short-text shares, written to a JSON file).

```bash
REF=v5.0 bash scripts/g5k/texts_tidy_job.sh        # CPU job: the pull request that tidies texts/
PR=<n> WORKERS=16 bash scripts/g5k/rebuild_job.sh  # CPU job: data/ and polygons/shapes/ from the extracts
```

`rebuild` (`georeset.rebuild`) then builds v5.0 without `sources/`. The polygons come from `extract_all` on each
of the 386 extracts (one `osmium export`, the three selections), each with its centroid and area on an
equal-area plane centred on it, whichever source kept it. A website's polygons are those tagged with its URL;
an article's, those its fetch resolved (`texts/osm/wiki_links`, with OSM ids instead of libosmium's area ids,
#226); a description's, the polygon whose tag it is. The sentences, their labels, translations and vectors are
the release's, keyed by row `id`: each row finds its text again (its URL, its permalink's document, or its
description's id) and only its places change. Nothing is uploaded unless every row keeps its text and finds
its places, and every other column is unchanged; `provenance/v5/rebuild.json` reports what changed.

## What places talk about

Two PCA maps on the card: the relevant sentences (multilingual, `embeddings`) and the relevant sentences in
English, original and translated (`embeddings` plus `embeddings_en`). `georeset.pca` builds them on
Grid'5000 (`pca-*` commands); `georeset.publish.themes` holds the maths and the maps.

Vectors: `microsoft/harrier-oss-v1-0.6b` in bf16, the instruction
`Identify the land use or land cover described`, L2-normalised and stored as float16.
Maps use the Equal Earth projection (`georeset.publish.geo`) and a single H3 resolution, 5 (about 250 km²);
the explorer opens at resolution 4 (`georeset.explorer.RESOLUTION`).
Each text counts once, in its own cell, and each cell takes the mean embedding of its texts; cells with fewer
than 20 sentences are dropped and PCA is fitted on the rest. The two passes over the shards (cells, cell means)
load the next shards in the background. The card shows the PCA only: its maps and each component's share of
variance, with no axis names or axis reports.

## English translations

`georeset.translate` adds four columns to every row of `data/` and `unlabelled/` of a release
(`text_en`, `translation`, `translation_language`, `translation_flags`) without changing any other column,
with [`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B) and the settings of the benchmark
that chose it ([`benchmarks/translation/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus/tree/main/benchmarks/translation), code in
[`provenance/code/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus/tree/main/provenance/code): greedy,
float16, output budget 3× the source tokens in [32, 2048] capped at 1,020 decoder positions, its failure checks, GlotLID v3).
The budget and the checks are kept in `translate/checks.py`, unchanged from the benchmark.
Everything runs on Grid'5000; working files live in a private Hub bucket, deleted at the end.

```
release v1.0 ──translate-plan──▶ bucket work/<unit>/<n>.parquet   distinct (language, text) to translate
   (CPU job)                     bucket routes/<unit>.parquet       website rows GlotLID reassigns
                                 bucket plan/<unit>.json            counts
             ──translate-work──▶ bucket results/<unit>/<n>.parquet  one GPU job per free GPU (dispatcher);
   (GPU jobs)                                                       work shards deleted once translated
             ──translate-assemble──▶ out/ (release + 4 columns, original columns checked equal), card
   (CPU job)
             ──translate-assemble─▶ a pull request on the dataset (not polygons); translate-finalize: merge, tag v1.1, delete the bucket
```

A unit is one language folder (all sources) or `unlabelled`. Routing (`translate.route`): English rows keep
their text; `website` sentences take GlotLID's label when it is another language with probability ≥ 0.9
(pages are labelled as a whole); Chinese is split into Simplified and Traditional by distinctive characters;
`fas_Arab`, `ekk_Latn`, `yue_Hani` map to NLLB's codes; Serbian Latin is transliterated to Cyrillic;
languages NLLB lacks are `unsupported`, unsplit texts `unsplit`. Each distinct text is translated once, keyed
by `sha256(code, text)[:16]`; the assembly routes rows again with the same code and the recorded overrides.

```bash
# on a Grid'5000 frontend, once; every job is a CPU or GPU job in the abaca queue, logging to
# ~/georeset-logs/GeoReSeT-Corpus/<job id>.{out,err} (the home cleanup prunes logs older than 30 days)
mkdir -p ~/georeset-logs/GeoReSeT-Corpus && cd ~
oarsub -n georeset-convert -p "gpu_count=0 AND memnode>=98304" -l nodes=1,walltime=1:30 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err \
  "bash <repo>/scripts/g5k/convert_model.sh"
oarsub -n georeset-plan -p "gpu_count=0" -l nodes=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "bash <repo>/scripts/g5k/plan_job.sh"
# GPU jobs on every site until no work shard is left (the GPU dispatcher of packages/common)
oarsub -q abaca -n dispatch -p "gpu_count=0" -l nodes=1,walltime=1:00 \
  "bash ~/georeset-repo/packages/common/scripts/dispatch_job.sh <repo>/configs/translate.toml"
# then
oarsub -n georeset-assemble -p "gpu_count=0 AND memnode>=98304" -l nodes=1,walltime=4:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "bash <repo>/scripts/g5k/assemble_job.sh"
georeset translate-finalize --pr <number>   # after reviewing the pull request the assembly opened
```

`<repo>` is the path of this package on the Grid'5000 site (`~/georeset-src`, a link into the clone
`~/georeset-repo` that `scripts/g5k/site_setup.sh` makes). The dispatcher and its settings
(`configs/translate.toml`, `configs/embed.toml`) are described in
[georeset-common's docs](https://noeflandre.github.io/GeoReSeT/common/dispatch/).

The GPU workers (`label-work`, `translate-work`, `embed-work`) log their progress, per shard or every 1,000
texts, to the shared Trackio Space
[NoeFlandre/GeoReSeT-trackio](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-trackio), project
`GeoReSeT-Corpus`, one run per job. `GEORESET_TRACKIO=` (empty) turns it off; tracking never changes an
output or fails a job.

## Explorer Space

The [Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) shows the sentences
LFM2.5 labelled relevant. `georeset explorer-build --release <tag or commit>` reads one release and writes the
Space's data: the map cells (every relevant sentence), a sample of about 1.5 million with at most the same number
per place and source, its FAISS index (vectors compressed to 128 bytes), the per-place mean vectors behind the PCA
layer (64 principal axes, computed on the spot for any filter) and a manifest with the release's revision and the
query model. It needs a node with 250 GB of memory or more.

`scripts/g5k/explorer_job.sh <tag or commit> [--pr]` builds and publishes on Grid'5000. `georeset
explorer-publish --data <out>` sends the data to the `explorer/` folder of the dataset, then the app in `space/`
to the Space. With `--pr`, the data goes as a pull request for review, and the app waits until it is merged.
Without `--data`, only the app goes. `make check` in `space/` runs ruff, ty, pytest at 100% coverage and keeps
`requirements.txt` in step with `pyproject.toml`.

## Reshard a folder

`georeset reshard --folder <folder>` rewrites one folder of the dataset as `train-NNNNN-of-MMMMM.parquet` files
of about `--target-mb` (300 by default), in one commit whose parent is the revision it read, so a folder that
changed meanwhile is left alone. Rows keep their order, so folders read side by side (sentences and vectors)
still line up, and the row count is checked before anything is sent. It streams the files in batches, so a file
larger than memory is fine; the node needs about twice the folder's size free in `/tmp`.

```bash
oarsub -q abaca -p "gpu_count=0" -l nodes=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err -n georeset-reshard \
  "FOLDER=embeddings bash <repo>/scripts/g5k/reshard_job.sh"
```

## Regroup the vector files for the Hub viewer

The Hub viewer reads a whole row group and gives up past 300 MB. `embedding.py` writes vector files in row
groups of at most 20,000 rows (about 32 MB) with a page index. `georeset regroup --folder <folder> --pr <n>`
rewrites a folder written before that rule: each file keeps its name, rows, order, schema and footer, is read
back and compared with its source, and the folder goes in one commit to the open Hub pull request `<n>`
(`hub.open_pull_request`). The node needs about twice the folder's size free in `/tmp`.

```bash
oarsub -q abaca -p "gpu_count=0" -l nodes=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err -n georeset-regroup \
  "FOLDER=embeddings PR=<n> bash <repo>/scripts/g5k/regroup_job.sh"
```

## Rewrite the shapes as MultiPolygons

`polygons/shapes` declares one geometry type in its GeoParquet footer, `"geometry_types": ["MultiPolygon"]`, so
readers that dispatch on the type (GeoPandas, DuckDB spatial, QGIS) get a single layer type. The writer
(`build.write.write_stream` with `geometry=`) turns each Polygon into a one-part MultiPolygon, refuses any other
type and writes row groups of 10,000 rows with a page index, which keeps every group far below the Hub
viewer's 300 MB. The CRS is left implicit: in GeoParquet that means `OGC:CRS84`, longitude then latitude on
WGS 84. `georeset multipolygons` rewrites a shapes table published before that rule: each file keeps its name,
rows, order and other columns, is read back and checked against its source, and the folder goes in one commit
to a new Hub pull request, whose number it prints (issue #397). The node needs about 6 GB free in `/tmp`.

```bash
oarsub -q abaca -p "gpu_count=0" -l nodes=1,walltime=2:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err -n georeset-multipolygons \
  "bash <repo>/scripts/g5k/multipolygons_job.sh"
```

## Map the raw OpenStreetMap input

The polygons come from the 386 Geofabrik extracts kept as
[`osm-geofabrik-raw-pbf-extracts`](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts)
(tag `v1.0`). Geofabrik serves only current extracts, so `georeset geofabrik-fetch --out <dir>` is how to get
these inputs again: it downloads the snapshot (or the `--region` extracts) and checks each file's SHA-256 against
the dataset's `extracts.csv`. `georeset geofabrik-index` rebuilds that index from the fetched files and the
Corpus manifests: each extract's region, OSM data timestamp, replication sequence and bounding box from its
header (`osmium fileinfo`), its size and SHA-256 (which must match its manifest), and its polygon count (the
manifest's `emitted_features`). On real extracts it gives the published rows byte for byte.

```bash
hf download NoeFlandre/GeoReSeT-Corpus --repo-type dataset --include "provenance/sources/description/manifests/*" --local-dir corpus
georeset geofabrik-index --pbf pbf/ --manifests corpus/provenance/sources/description/manifests/ --out extracts.csv
```

`georeset geofabrik-count` runs `osmium export` on a share of them, with the polygon selection of
the Corpus extraction (`src/georeset/osmium-export.json`), and writes each polygon's OSM type, id and H3 cell
(resolution 5, from its centroid; the Corpus maps use 4) to one Parquet file per extract. `georeset geofabrik-map` counts each OSM
object once, even when it is in several extracts, and draws polygons per cell in the style of the card's maps.
The map is `assets/polygons_map.png` of that dataset. Spread the counting over sites (each job runs `WORKERS`
shares side by side), gather the cells on one site, then draw:

```bash
oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=4:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err \
  "FIRST=0 WORKERS=16 SHARDS=64 bash <repo>/scripts/g5k/geofabrik_count_job.sh"
rsync -a <other site>:geofabrik-cells/ ~/geofabrik-cells/
oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=1:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err \
  "bash <repo>/scripts/g5k/geofabrik_map_job.sh"
```

The upstream datasets kept only some of those polygons. `georeset extract --source {description,website,wiki}
<extract>.osm.pbf <out>.parquet` applies one source's selection (`src/georeset/extract.py`, each rule pointing to
the function it reproduces in the bundles under `provenance/code/`) to the same `osmium export`, and writes the
kept polygons' OSM type, id, name, tags (JSON) and geometry (WKB). On Albania it gives the published
description and wiki polygons exactly, and the website polygons plus one way that upstream's pyosmium handler
dropped (see the module's notes).

```bash
georeset geofabrik-fetch --out pbf/ --region albania-latest
georeset extract --source website pbf/albania-latest.osm.pbf website/albania-latest.parquet
```

Each upstream dataset recorded its runs in its own shape, kept unchanged in its folder: description one
`manifests/<extract>.manifest.json` per extract, website one `manifests/sources.json`, wiki one
`manifests/processed_pbfs.json`. `georeset sources-extracts --out extracts.csv` reads the three into
`sources/extracts.csv` of the Corpus (`src/georeset/sources/extracts.py`): one row per source and extract, with
the same columns for every source. Each row names its input by the snapshot's file, SHA-256 and size, and
`input_matched_by` says what ties the source's own record to that file: its SHA-256 (description), its size and
modification time, the same as description's (website), or its name alone (wiki). Then come the polygon file the
source wrote, its SHA-256 and rows, and when the run started and finished (wiki recorded neither). A record that
disagrees with the snapshot, or a source without every extract, stops the command.
