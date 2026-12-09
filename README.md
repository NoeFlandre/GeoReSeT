# GeoReSeT geotagged photos

[![CI](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/NoeFlandre/GeoReSeT-geotagged-photos)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT-geotagged-photos?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--geotagged--photos-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT-geotagged-photos/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

![How the dataset is made](dataset/assets/pipeline.png)

Recovers the photos behind the public links of the geotagged photo table of the GeoReSeT corpus, stores them as
Parquet on the Hugging Face Hub, and describes each one: a SigLIP2 embedding, a landscape score, two one-paragraph
captions (Gemma 4 E4B-it and LFM3-VL-2B) and their Harrier embeddings. All the heavy work runs on
[Grid'5000](https://www.grid5000.fr).

- Dataset: [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos)
- Source photo table and cluster viewer data (read only): the `NoeFlandre/ananthu-data` bucket on the Hub

What is done and what is next: [docs/status.md](docs/status.md).

## Pipeline

```
# Photos
manifest              every photo with a public https link                        -> manifest.parquet (local)
landscape             the iNaturalist landscape subset, as manifest rows (source inaturalist)
fetch                 download per source, shards of about 40 MB of images        -> data/<source>/shard-NNNNN.parquet
mapillary-fetch       the mapillary:// rows through the Graph API, capped          -> data/mapillary/shard-NNNNN.parquet
platform-density      photos per H3 cell of each platform against the cap of 1,000 (report)
cap                   the photos above the cap of 1,000 per H3 cell, seeded (no change on the Hub)
rewrite-cap           remove those photos from the shards, the index and the flags
index                 status of every photo of the source table                   -> index/part-NNNNN.parquet
shape                 360° check of the stored images (is_360)                    -> flags/<source>/shards-AAAAA-BBBBB.parquet
location              location artifacts from the index and captions (bad, coarse, -> the same flags table
                      stacked, at sea, aircraft view, not a photo, bad timestamp)

# Image embeddings and landscape score
embed                 SigLIP2 embedding of each stored photo                      -> embeddings/<source>/shard-NNNNN.parquet
landscape-embeddings  the subset's embeddings, copied read only                   -> embeddings/inaturalist/part-NNNNN.parquet
landscape-score       landscape score of each embedded photo (one prompt)         -> scores/<source>/shard-NNNNN.parquet
landscape-mosaic      three thresholds per source, one mosaic each                -> assets/scores_landscape_<source>.jpg

# Captions, by Gemma 4 E4B-it and LFM3-VL-2B
dispatch              caption workers on Grid'5000 GPUs until every shard is done -> captions/<model>/<source>/shard-NNNNN.parquet
caption               one caption worker (run by dispatch, one GPU)
caption-embed         Harrier embedding of each caption                           -> caption_embeddings/<model>/<source>/
caption-embed-queue   the same, for the shards of a site queue (GPU)
caption-similarity    cosine of each photo's two caption embeddings               -> caption_similarity in the flags table
caption-pca           PCA maps of the caption embeddings, per platform            -> assets/

# Publication
reshard               split any Parquet file above 50 MB, same rows               -> replaces the big files, one commit per group
maps                  two maps (counts, PCA) of each subset, landscape and platforms -> assets/*.png
card                  dataset card, statistics computed from the index            -> README.md of the dataset
explorer              the sample of the explorer Space (plan, thumbs, assemble, publish) -> the Space and its data repository
verify                every file under 50 MB, one file per shard number, each photo once -> report, exit status 1 on failure
private               the images whose license does not allow sharing them, to the private repo -> the private dataset

# Audits and repairs
gaps                  stored photos with no caption, per platform and shard
```

Every step is a command of one command line: `georeset-photos <command>` (or `python -m georeset_photos <command>`).
`georeset-photos --help` lists them, and `georeset-photos <command> --help` shows the options of one. The exit status
is 0 when the step finished, 1 when it failed (or `verify` found a problem), 2 on a usage error (an unknown command
or option, a bad value), and for `dispatch` 3 when its time budget is spent and 4 when an older dispatcher runs.
Inputs and work files come from the environment:
`PHOTOS_INPUTS` (folder with `raw/`, `ananthu/`, `data/photos/`), `PHOTOS_WORK` (work folder), `HF_TOKEN` (write
token, never committed).

Every Parquet file on the Hub stays under 50 MB so the Hub can preview it, and no folder holds more than 10,000
files. The Hub allows 128 commits per hour, so writes are batched: `CommitBuffer` sends about 1 GB per commit, a
re-shard group commits its new files and its deletions together, and the caption dispatcher is the only writer
of the captions, at most one commit of up to 1,000 files every 10 minutes. A rate-limited commit (429) waits and
tries again.

`fetch` resumes: photos already on the Hub with status `ok`, or refused for good (`http_403`, `http_404`,
`http_410`), are skipped. `reshard` is idempotent. The captions resume from the Hub: a shard with a caption file is
never captioned again.

## Grid'5000

### Settings

The job scripts (`scripts/g5k/`) name no machine path: each runs the checkout it sits in, and reads the rest from
the environment, with these defaults.

| Variable | Default | What |
| --- | --- | --- |
| `HF_TOKEN` | read from `HF_TOKEN_PATH` | the Hub token of the jobs |
| `HF_TOKEN_PATH` | `~/.hf_token` (mode 600) | the file that holds it ([docs/abaca.md](docs/abaca.md#container-images)) |
| `MLY_TOKEN_FILE` | `~/.config/georeset/mapillary_token` | the Mapillary Graph API token, for `mapillary-fetch` |
| `PHOTOS_INPUTS`, `PHOTOS_WORK` | `.`, `work` | inputs and work files of the CPU steps (`cpu_job.sh` sets a node-local one) |

The dispatcher reaches every site with paths relative to the home there, set once in
`src/georeset_photos/g5k/`: the checkout `georeset/`, the work folder `georeset-work/` (`dispatch.py`, `oar.py`)
and one caption environment per model, `georeset-*-env/` (`models.py`).

### Captions

`python -m georeset_photos dispatch` keeps caption workers running on every suitable GPU of Grid'5000 until every photo
shard has its caption file on the Hub. It runs in an Abaca CPU job on Nancy and reaches the other sites through
their frontends over ssh. Each site has a work folder in its home directory (`georeset-work`):

```
queue/<source>/<shard>        shards waiting for a worker of the site
claimed/<job>/<source>/<shard>  shards a worker took (an atomic rename, so a shard has one worker)
outbox/<source>/<shard>       finished caption files, waiting for the dispatcher
READY                         version of the prepared caption environment of the site
```

Every minute the dispatcher (`src/georeset_photos/g5k/plan.py` decides, `dispatch.py` acts):

- gives the shards of ended workers back to their queue, and keeps a dozen shards queued per running worker,
  taking shards back from sites with no running worker so the end of the run is never stuck on one site;
- collects the outboxes and commits their captions to the Hub every 10 minutes;
- submits one-GPU workers on the Abaca pools of `src/georeset_photos/g5k/policy.py` (NVIDIA, bfloat16, 40 GB or more: 31
  clusters on 4 sites; `--abaca-only`, so no default queue and no besteffort), at most 100 at once, keeping at most 2
  waiting jobs per cluster, and none the work left does not need;
- prepares a site that lacks the caption environment (`scripts/g5k/prepare.sh`: the vLLM virtualenv packed as
  one file and the model files, about 20 GB);
- leaves a cluster alone for 2 hours after two of its workers ended without a shard.

A worker (`scripts/g5k/caption_worker.sh`, then `python -m georeset_photos caption`) unpacks the environment on its
node, copies the model into memory, and sizes vLLM to its GPU: 256 sequences at once on 40-48 GB, 512 on 80-96 GB,
768 on 140 GB, with twice as many photos per call, made of whole shards. The next shards are read from the Hub
and decoded while the GPU works. It stops claiming 20 minutes before its 4-hour walltime, or after 5 minutes
with an empty queue.

The dispatcher job lasts 12 hours and first queues its successor (`oarsub -a`), which starts when it ends for any
reason. It stops, and cancels its successor, once every caption is on the Hub, then submits a CPU job that
rebuilds the dataset card.

### Usage policy

The rules come from the [usage policy](https://www.grid5000.fr/w/Grid5000:UsagePolicy) and the
[Abaca page](https://www.grid5000.fr/w/Production), and are tested in `tests/test_g5k_policy.py`:

- Abaca clusters (Grenoble, Nancy, Rennes, Sophia): the Abaca queue at any time, 4-hour jobs; no advance
  reservations. All caption and embedding work runs here (`dispatch --abaca-only`, `cpu_job.sh embed`).
- Other clusters: the default queue only outside working days 09:00-19:00 (Paris), with a walltime that ends 30
  minutes before the next 09:00; a waiting job that could still cross 09:00 is cancelled. In working hours they are
  used only in the besteffort queue.
- Besteffort: at most 12 jobs at once, as approved by the Grid'5000 staff for this project.
- Nothing runs on a frontend but ssh commands, `oarsub`, and the small work-folder script.

Check any time with `usagepolicycheck -t` on a frontend.

### Start, follow, stop

Check the code out on the site's frontend, from GitHub (CPU jobs run the image of that commit, see below):

```bash
ssh -J <login>@access.grid5000.fr <login>@<site>.grid5000.fr \
    'git -C georeset pull --ff-only || git clone https://github.com/NoeFlandre/GeoReSeT-geotagged-photos georeset'
```

Start the dispatcher (does nothing if one is running or waiting):

```bash
ssh -J <login>@access.grid5000.fr <login>@<site>.grid5000.fr bash georeset/scripts/g5k/start.sh
```

Follow progress (refreshes every minute; Ctrl-C to leave, the run goes on):

```bash
ssh -t -J <login>@access.grid5000.fr <login>@<site>.grid5000.fr 'TERM=xterm-256color watch -t -n 60 python3 georeset/src/georeset_photos/g5k/status.py georeset-work/status.json'
```

Each worker also logs its batches (shards, photos, photos per second) to the shared Trackio Space
[NoeFlandre/GeoReSeT-trackio](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-trackio), project
`GeoReSeT-geotagged-photos`, one run per job. `GEORESET_TRACKIO=` (empty) turns it off; tracking never
changes a caption or fails a job.

Stop everything: `oardel` the `gdisp` jobs on Nancy, then the `gcap-*` and `gprep` jobs on each site
(`oarstat -u`). Shards claimed by a stopped worker go back to the queue at the next start.

Logs: `~/georeset-logs/GeoReSeT-geotagged-photos/<job id>.{out,err}` on each site, the folder every GeoReSeT repository logs under; the home cleanup deletes those older than 30 days with `python -m georeset_common.log prune`.

### Other heavy steps

`scripts/g5k/cpu_job.sh COMMAND [OPTIONS]` runs any pipeline command on a CPU node, from the container image that
CI pushes to [`cr.hf.co/noeflandre/georeset-geotagged-photos`](https://huggingface.co/containers/NoeFlandre/georeset-geotagged-photos)
on every merge to main, tagged with the commit: the job pulls the image of the checked-out commit once per node into
`/tmp` and records its digest in the cards it writes (see [the abaca helper](docs/abaca.md#container-images)). To run a
branch before merging, run the Image workflow on it ("Run workflow") and check it out on the frontend. Embeddings of new shards run this way, one job per part of a source, on Abaca:

```bash
oarsub -q abaca -p gpu_count=0 -l core=8,walltime=4:00 -O georeset-logs/GeoReSeT-geotagged-photos/%jobid%.out \
    -E georeset-logs/GeoReSeT-geotagged-photos/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh embed --source mapillary --part 0/8 --budget-minutes 200"
```

`scripts/g5k/when_done.sh "JOB IDS" COMMAND` waits until the given jobs have ended, then runs COMMAND, for example
`card` once a job that rewrites the index has finished.

Any other command runs the same way, for example `card`:

```bash
oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 -O georeset-logs/GeoReSeT-geotagged-photos/%jobid%.out \
    -E georeset-logs/GeoReSeT-geotagged-photos/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh card"
```

For example `landscape-score`, `landscape-mosaic preview --out <preview folder>`, `landscape-mosaic publish`,
`card`, `verify` and `mapillary-fetch --limit 2000` (with the Graph API token
in `<token file>`, mode 600).

### The explorer Space

The [explorer Space](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) maps every openly
licensed photo: counts and mean caption embeddings per H3 cell and platform (`explorer counts`, `explorer means`).
Search and the photos listed use a sample of about 460,000: in each cell the map shows, at every Detail size,
the openly licensed photo of each platform with the smallest hash of its platform and id, so every cell's panel has
photos whatever the platform filter. Each comes with a WebP thumbnail, both captions and both caption embeddings. One CPU job builds the sample from one commit of the dataset (about 1 hour:
it reads every image shard once) and sends it, with the code of `space/`, to the Space:

```bash
oarsub -q abaca -p gpu_count=0 -l host=1,walltime=4:00 -O georeset-logs/GeoReSeT-geotagged-photos/%jobid%.out \
    -E georeset-logs/GeoReSeT-geotagged-photos/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh explorer all --revision <commit> --workers 16"
```

`explorer publish --code-only --revision <commit>` updates the code alone. Only openly licensed photos are kept, each
credited with a link to its source page (`src/georeset_photos/attribution.py`); see `space/README.md`.

## Quick start (CPU steps)

```bash
uv sync
export PHOTOS_INPUTS=/path/to/inputs PHOTOS_WORK=/path/to/work HF_TOKEN=...
uv run georeset-photos manifest
uv run georeset-photos fetch --source mapillary --workers 16
uv run georeset-photos embed --source mapillary
uv run georeset-photos index
uv run georeset-photos card
uv run georeset-photos verify
```

## Layout

| path | what |
|---|---|
| `src/georeset_photos/cli.py` | the command line: `georeset-photos <command>` |
| `src/georeset_photos/config.py` | input and work folders and the token, from the environment |
| `src/georeset_photos/schema.py` | Parquet columns, Hugging Face features (`Image` for the photo bytes), size limits |
| `src/georeset_photos/hub.py` | every read and write on the dataset repo; batched commits |
| `src/georeset_photos/contracts.py` | data contracts every Parquet file keeps before a commit sends it |
| `src/georeset_photos/manifest.py`, `landscape.py` | the photos with a public link; the iNaturalist landscape subset |
| `src/georeset_photos/download.py`, `fetch.py` | one download with retries; shards of images |
| `src/georeset_photos/mapillary_fetch.py` | the mapillary:// photos through the Graph API |
| `src/georeset_photos/embed.py`, `landscape_embeddings.py` | SigLIP2 embeddings |
| `src/georeset_photos/landscape_score.py`, `landscape_mosaic.py` | landscape score and its mosaics |
| `src/georeset_photos/caption.py`, `model.txt`, `prompts/` | the caption worker, the model revision, the prompts |
| `src/georeset_photos/g5k/` | Grid'5000: pools and policy, OAR, site work folders, planning, the dispatcher, progress |
| `src/georeset_photos/maps.py`, `card.py`, `verify.py` | maps, dataset card, checks on the Hub |
| `src/georeset_photos/explorer.py`, `attribution.py` | the sample of the explorer Space; licenses and credits of the photos shown |
| `space/` | the [explorer Space](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer): map, search, caption comparison (its own README) |
| `src/georeset_photos/shape.py` | the 360° check: `is_360` and its edge score in `flags/` |
| `src/georeset_photos/cap.py`, `platform_density.py`, `camera_traps_audit.py` | density cap; audits in `meta/audits/` |
| `scripts/g5k/` | job scripts: dispatcher, worker, site preparation, CPU steps; `caption-env/` (vLLM) |
| `dataset/TEMPLATE.md` | prose of the dataset card |
| `tools/hero/`, `dataset/assets/pipeline.png` | the hand-drawn pipeline at the top of the card (Node, rough.js; `make hero`) |
| `tests/` | tests, no network (an in-memory hub in `tests/fakes.py`) |

## Quality

```bash
make check     # every check below, as CI runs it
make mutate    # mutation testing with mutmut, and its floor
make card      # the dataset card on the Hub against the Hub files
```

| Check | Tool | What it enforces |
|---|---|---|
| Format and lint | ruff, every rule (`select = ["ALL"]`) | one style; Google docstrings; complexity at most 5 per function; Hub downloads only through `hub.py` |
| Types | ty, every rule an error | every signature typed, `Any` only for raw JSON and Hub rows |
| Architecture | import-linter (`make imports`) | layers (command line, Hub client, shared basics), no import cycle, `huggingface_hub` only in `hub.py` (and the Space and caption publishers), torch, transformers and vLLM only in the GPU steps |
| Dependencies | deptry (`make deps`) | every import declared, every declared dependency used |
| Dead code | vulture, twice | unused code, then code that only the tests use |
| Duplicates | pylint duplicate-code | no copied blocks of 4 lines or more |
| Spelling | typos (`make spelling`) | no typo in code, docs or comments; licence and cluster names listed in `pyproject.toml` |
| Workflows | zizmor (`make workflows`) | least-privilege permissions, no persisted checkout credentials, pinned actions |
| Tests | pytest, warnings as errors | 100% branch coverage, no network |
| Properties | Hypothesis (`tests/test_properties.py`) | rules that hold for any input: every cell the map shows keeps a photo of each of its platforms, the cap keeps exactly its quota, counts and caption means cover every photo |
| End to end | `tests/test_end_to_end.py`, `space/tests/test_smoke.py` | every explorer step on a tiny dataset through to a dry-run publish, and every cell the Space then shows lists a photo; the Space's page is served and a click on a cell reaches its panel through Gradio |
| Differential | `space/tests/test_differential.py` | the Space's pooled place means and PCA colours, rewritten for speed, match the code they replaced on random inputs |
| Risk | `georeset_common.crap` | CRAP score below 6 for every function, the Space's too |
| Shared files | `georeset_common.sync --check` (`make shared`) | `image.sh`, `abaca.md`, `mkdocs.base.yml` and the Space's encoder match the pinned [GeoReSeT-common](https://github.com/NoeFlandre/GeoReSeT-common) |
| Data | `contracts.py`, at run time | before any commit, and before the explorer sample is sent: photos named and unique, licensed, stored photos on the globe, landscape scores in [0, 1] |
| Mutation | mutmut, nightly (`.github/workflows/mutation.yml`) | the share of mutants the tests catch stays at or above `MUTATION_FLOOR` (Makefile), which only goes up; `georeset_common.mutation` |
| Dataset card | nightly (`.github/workflows/card.yml`) | every config of the card matches files on the Hub, and every column its field tables name is in a Parquet file; `georeset_common.card_check` |

Run them on a Grid'5000 node too, for example in an Abaca CPU job.

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## Part of GeoReSeT

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface.
It has three repositories, each with its dataset on the Hugging Face Hub:

| Repository | Dataset | What it does |
|---|---|---|
| [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance by two LLMs, translated to English and embedded. |
| [GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos from public platforms and describes each one: two captions, their embeddings and a landscape score. |
| [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates both: how well an LLM or a nearest-neighbour vote recovers the EUNIS habitat or WorldCover land cover of a place from its sentences or its photo captions. |

The corpus and the photos are built independently; the assessment reads both, each pinned to a fixed revision.
All heavy computation runs on [Grid'5000](https://www.grid5000.fr). Each repository's `docs/status.md` says what is
done and what is next; open items are GitHub issues labelled `pending`.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

The code is released under the [MIT License](LICENSE). Every photo in the dataset keeps its own license, given per row and on the dataset card.
