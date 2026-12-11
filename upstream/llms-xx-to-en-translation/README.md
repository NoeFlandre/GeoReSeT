# llms-xx-to-en-translation

> **Archived (2026-12-09).** This benchmark is now part of [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus):
> the budget and failure checks the corpus reuses are in `src/georeset/translate/checks.py`, and the results are in the
> [Corpus dataset](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus/tree/main/benchmarks/translation) under
> `benchmarks/translation/`. This repository is read-only and kept as the code behind those results.

Reproducible benchmark that ranks open translation models on X→English, to find the best model for the
GeoReSeT corpus (about 71.5M non-English sentences of short, place-name-dense text from Wikipedia, websites,
Wikivoyage and OpenStreetMap descriptions).

The corpus is used only to understand what the text looks like. It is never translated.

[![CI](https://github.com/NoeFlandre/llms-xx-to-en-translation/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFlandre/llms-xx-to-en-translation/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://noeflandre.github.io/llms-xx-to-en-translation/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97-dataset-yellow)](https://huggingface.co/datasets/NoeFlandre/llms-xx-to-en-translation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Status

Done. Seventeen models were scored on five benchmarks; the results and their card are on the
[Hub](https://huggingface.co/datasets/NoeFlandre/llms-xx-to-en-translation). GeoReSeT-Corpus translates with the
settings chosen here.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Core dependencies only; GPU and neural-metric dependencies are
installed on Grid5000 and are not needed here.

```bash
uv sync
uv run xx2en --help
uv run xx2en check-configs
uv run xx2en coverage
```

Every workflow is a subcommand of `xx2en`. Run `uv run xx2en <command> --help` for its options. Exit codes:
0 done, 1 failed (with a message on stderr), 2 usage error.

| Command | What it does |
|---|---|
| `check-configs`, `coverage`, `plan` | validate configs, write the coverage matrix, list allowed work |
| `run` | translate a small sample on a node (vLLM or transformers) |
| `work`, `score` | generation and scoring jobs for one model on Grid5000 |
| `dispatch` | keep tiny jobs running until every shard and score is in the dataset |
| `card` | rebuild the dataset card and upload it as `README.md` (`--no-upload` to skip) |
| `snapshot` | refresh `data/benchmark_inventory.json` from the Hub (metadata only; needs a token) |
| `check-shards` | list Tatoeba shards whose stored sources no longer match the pinned test files |
| `smoke-metrics` | score two toy segments with COMET-22, MetricX-24 and GlotLID |
| `free-gpus` | count free GPUs from `oarnodes` output on stdin |

`scripts/g5k/` holds only the shell wrappers that OAR runs on Grid5000 nodes; each one calls an `xx2en` command.

## Benchmarks (X→EN)

| Benchmark | Origin | Used for | Notes |
|---|---|---|---|
| WMT22 X→EN | native | native-source check | cs, de, is, ru, zh |
| WMT23 X→EN | native | native-source check | de, he, is, ja, ru, uk, zh |
| Tatoeba Challenge | mixed | long tail | 100 languages; community-written pairs, direction of authorship not recorded |
| FLORES+ devtest | English-origin | core Wikipedia-domain set | sources written in English, translated out |
| NTREX-128 | English-origin | news | same caveat as FLORES+ |

WMT24 is not used at all. WMT24++ is English-source and excluded.

FLORES+ and NTREX are English-origin, so for X→EN the source is a human translation. Results on them should be
reported with and without those sets.

## Models

Twenty candidates, one YAML each in [configs/models](configs/models). Selection criteria: stated support in the
requested families, runnable on one 96 GB GPU in bf16 (two-GPU runs excluded for now), and an accessible license.
Gated repositories are included only where the account has access. The most recent dedicated MT model found is
Hy-MT2 (2026); older MT models (Tower-Plus, Seed-X, Hunyuan-MT, EuroLLM) were not added.

Official language lists are still `pending`; the runner will refuse any model whose list is pending.

## Layout

```
configs/                one YAML per model and per benchmark, plus languages.yaml
data/                   committed benchmark inventory (metadata only)
scripts/g5k/            OAR job wrappers (shell only) that call xx2en on Grid5000 nodes
src/xx_to_en/           the package: cli plus config, plan, runner, backends, metrics, dispatch, card, and maintenance modules
tests/                  pytest suite
```

## Development

```bash
uv sync
make check   # ruff, typos, zizmor, ty, pytest with coverage, CRAP < 6, docs: everything CI runs
make mutate  # mutation testing, run every night by the Mutation workflow
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [known weaknesses](docs/tech-debt.md).

## Data and compute policy

- Corpus: read only its metadata (configs, row counts, tags). Corpus rows are never downloaded or translated.
- Throughput for the ~71.5M-sentence estimate is measured on benchmark sentences and extrapolated.
- Compute: Grid5000. Frontends are used only for job submission; jobs run on nodes. Model weights are downloaded
  per job to node-local `/tmp`, never to home directories.
- Generated outputs and metrics will be published to a Hugging Face dataset named like this repository, with a
  dataset card that records GPUs, software versions, seeds, decoding settings and failure rates.
- Nothing generated is kept on the development machine beyond small caches.

## Citing Grid'5000

Publications with results from Grid'5000 must acknowledge it, following the
[Grid'5000 acknowledgment statement](https://www.grid5000.fr/w/Grid5000:UsagePolicy).

## License

The code is released under the [MIT License](LICENSE). Source and reference text in the outputs
keep their benchmark licences: FLORES+ and NTREX CC-BY-SA-4.0, Tatoeba CC-BY 2.0 FR, WMT per test
set. Model licences (Gemma terms, PLaMo and LFM "other", CC-BY-NC for NLLB and Tiny Aya) apply to
the weights, not to the outputs in this repository.
