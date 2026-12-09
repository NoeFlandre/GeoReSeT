# Development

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
| Workflows | zizmor (`make workflows` at the root) | least-privilege permissions, no persisted checkout credentials, pinned actions |
| Tests | pytest, warnings as errors | 100% branch coverage, no network |
| Properties | Hypothesis (`tests/test_properties.py`) | rules that hold for any input: every cell the map shows keeps a photo of each of its platforms, the cap keeps exactly its quota, counts and caption means cover every photo |
| End to end | `tests/test_end_to_end.py`, `space/tests/test_smoke.py` | every explorer step on a tiny dataset through to a dry-run publish, and every cell the Space then shows lists a photo; the Space's page is served and a click on a cell reaches its panel through Gradio |
| Differential | `space/tests/test_differential.py` | the Space's pooled place means and PCA colours, rewritten for speed, match the code they replaced on random inputs |
| Risk | `georeset_common.crap` | CRAP score below 6 for every function, the Space's too |
| Shared files | `georeset_common.sync --check` (`make shared`) | `image.sh`, `abaca.md`, `mkdocs.base.yml` and the Space's encoder match the pinned [`packages/common`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/common) |
| Data | `contracts.py`, at run time | before any commit, and before the explorer sample is sent: photos named and unique, licensed, stored photos on the globe, landscape scores in [0, 1] |
| Mutation | mutmut, nightly (`.github/workflows/mutation.yml`) | the share of mutants the tests catch stays at or above `MUTATION_FLOOR` (Makefile), which only goes up; `georeset_common.mutation` |
| Dataset card | nightly (`.github/workflows/card.yml`) | every config of the card matches files on the Hub, every column its field tables name is in a Parquet file, and its headings and table columns match `dataset/card.skeleton`; `georeset_common.card_check` |
| Card structure | `make test` and `card.main` | the template renders the frozen structure of `dataset/card.skeleton`, and `card.main` refuses to upload a card that leaves it, or whose tables and figures lack a legend (an intro paragraph before, an italic `*Table: …*` or `*Figure: …*` caption after; `georeset_common.skeleton.missing_legends`). Only generated numbers change between releases: a new section, heading or column rewrites the skeleton in the same pull request, with the reason (`python -m georeset_common.skeleton write dataset/README.md dataset/card.skeleton`) |

Run them on a Grid'5000 node too, for example in an Abaca CPU job.

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](https://github.com/NoeFlandre/GeoReSeT/blob/main/CONTRIBUTING.md).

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
| `src/georeset_photos/maps.py`, `card.py`, `stac.py`, `verify.py` | maps, dataset card, its STAC Collection, checks on the Hub |
| `src/georeset_photos/explorer.py`, `attribution.py` | the sample of the explorer Space; licenses and credits of the photos shown |
| `space/` | the [explorer Space](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer): map, search, caption comparison (its own README) |
| `src/georeset_photos/shape.py` | the 360° check: `is_360` and its edge score in `flags/` |
| `src/georeset_photos/cap.py`, `camera_traps_audit.py` | density cap; audits in `meta/audits/` |
| `scripts/g5k/` | job scripts: dispatcher, worker, site preparation, CPU steps; `caption-env/` (vLLM) |
| `dataset/TEMPLATE.md` | prose of the dataset card |
| `tools/hero/`, `dataset/assets/pipeline.png` | the hand-drawn pipeline at the top of the card (Node, rough.js; `make hero`) |
| `tests/` | tests, no network (an in-memory hub in `tests/fakes.py`) |
