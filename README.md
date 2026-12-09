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

## Usage

Requires [uv](https://docs.astral.sh/uv/). The command is `georeset-photos`; the steps, in order, are on
[How it's built](docs/pipeline.md), and the jobs that run them on [Grid'5000](docs/grid5000.md).

The CPU steps, from a checkout:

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

## Development

```bash
make check     # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make mutate    # mutation testing with mutmut, and its floor
make card      # the dataset card on the Hub against the Hub files
```

Quality requirements, thresholds and the layout of the code are in [docs/development.md](docs/development.md).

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
