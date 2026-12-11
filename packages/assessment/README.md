# GeoReSeT Corpus Assessment

[![CI](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/tag/NoeFlandre/GeoReSeT?filter=assessment-v*&label=release)](https://github.com/NoeFlandre/GeoReSeT/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--Corpus--Assessment-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT/assessment/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](../../CODE_OF_CONDUCT.md)

![How the corpus and the photo captions are scored](src/georeset_corpus_assessment/assets/pipeline.png)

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
[docs/grid5000.md](docs/grid5000.md#container-image).

## Development

```bash
make sync    # install dependencies
make check   # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make hero    # redraw the eval pipeline at the top of the card (Node; see ../common/tools/hero)
```

Quality requirements and thresholds are in [docs/development.md](docs/development.md).

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Part of GeoReSeT

This package is one of the four in the [GeoReSeT monorepo](../../README.md), which explains how they fit
together.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The dataset has its own license, given on its card on the Hub.
