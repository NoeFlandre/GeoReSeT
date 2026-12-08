# GeoReSeT Corpus Assessment

[![CI](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/NoeFlandre/GeoReSeT-Corpus-Assessment)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT-Corpus-Assessment?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--Corpus--Assessment-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT-Corpus-Assessment/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

Measures how much the [GeoReSeT corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) and the
[GeoReSeT photo captions](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) tell about the
place they describe. An LLM (Qwen3.5-9B) reads one sentence or one caption and names the land classes of the place,
scored against two maps: the EUNIS habitat map, at three levels of its hierarchy, and ESA WorldCover 2021. A
nearest-neighbour vote over the text embeddings, with test regions held out, is the second method; a one-word
baseline is the floor. Every score carries a 95% bootstrap interval.

The pools compare the corpus' land-use labels (sentences labelled relevant or not, by LFM2.5 and by Gemma), original
text against its English translation, and the two photo captioners. Results, per pool and per method, are in
[`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment).
Method and Grid'5000 runbook: [docs/evaluation.md](docs/evaluation.md).

## Usage

Requires [uv](https://docs.astral.sh/uv/). The command is `georeset-assess`:

```bash
uv sync
uv run georeset-assess --help
```

Every step is one command (`georeset-assess <command> --help` lists its options). Exit
codes: 0 done, 1 failed (traceback in the log), 2 usage error.

The model runs on GPU nodes of Grid'5000, from the container image that CI pushes to
[`cr.hf.co/noeflandre/georeset-corpus-assessment`](https://huggingface.co/containers/NoeFlandre/georeset-corpus-assessment)
on every merge to main (`docker pull cr.hf.co/noeflandre/georeset-corpus-assessment:<commit>`); see
[docs/evaluation.md](docs/evaluation.md#container-image).

## Development

```bash
make sync    # install dependencies
make check   # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make hero    # redraw the eval pipeline at the top of the card (Node; see tools/hero)
```

Quality requirements and thresholds are in [docs/code-quality.md](docs/code-quality.md).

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

The code is released under the [MIT License](LICENSE). The dataset has its own license, given on its card on the Hub.
