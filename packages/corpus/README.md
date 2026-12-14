# GeoReSeT Corpus

[![CI](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/tag/NoeFlandre/GeoReSeT?filter=corpus-v*&label=release)](https://github.com/NoeFlandre/GeoReSeT/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--Corpus-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT/corpus/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](../../CODE_OF_CONDUCT.md)

![How the corpus is made](src/georeset/publish/assets/hero.png)

Builds and publishes [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):
multilingual sentences from websites, OpenStreetMap descriptions and Wikipedia / Wikivoyage articles, each tied to
the OpenStreetMap polygon it describes and labelled for land-use / land-cover relevance by an LLM. The pipeline also
translates the sentences to English and embeds them.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run georeset --help   # one command per step of the pipeline
```

To use the data, you need none of this: load it from the Hub (see the [repository README](../../README.md#use-the-data)).
The release is built from the Geofabrik extracts and the fetched text by `georeset rebuild`, then labelled,
translated and embedded by Grid'5000 jobs ([pipeline](docs/pipeline.md)).

The [GeoReSeT Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) Space, a world
map of the corpus with semantic search, lives in [`space/`](space/README.md); `georeset explorer-build` writes its data.

Labelling, translation and embedding run as Grid'5000 jobs (`scripts/g5k/`), from the container images that CI pushes
to [`cr.hf.co/noeflandre/georeset-corpus`](https://huggingface.co/containers/NoeFlandre/georeset-corpus) on every
merge to main, tagged with the commit (`docker pull cr.hf.co/noeflandre/georeset-corpus:<commit>`; see
[Grid'5000 jobs](docs/abaca.md#container-images)). See [`docs/`](docs/index.md) for the pipeline, the commands and
the dataset layout.

## Development

```bash
make check   # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make docs    # documentation site
make hero    # the pipeline drawing at the top of the card (common/tools/hero, Node)
```

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Part of GeoReSeT

This package is one of the four in the [GeoReSeT monorepo](../../README.md), which explains how they fit
together.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The dataset keeps the licenses of its sources (ODbL for OpenStreetMap, CC BY-SA for Wikipedia and Wikivoyage), given per row and on its card.
