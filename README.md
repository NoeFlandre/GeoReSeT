# GeoReSeT

[![CI](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml?query=branch%3Amain)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT/)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface. This
repository holds all of its code, as four Python packages, each with its dataset on the Hugging Face Hub:

| Package | Dataset | What it does |
|---|---|---|
| [`packages/corpus`](packages/corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance by two LLMs, translated to English and embedded. |
| [`packages/photos`](packages/photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos from public platforms and describes each one: two captions, their embeddings and a landscape score. |
| [`packages/assessment`](packages/assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates both: how well an LLM or a nearest-neighbour vote recovers the EUNIS habitat or WorldCover land cover of a place from its sentences or its photo captions. |
| [`packages/common`](packages/common) | | The code and tooling the three others share: Hub retries, Grid'5000 helpers, card checks, quality gates and the shared job files. |

The corpus and the photos are built independently; the assessment reads both, each pinned to a fixed revision.
The preprint's version 0 uses Corpus **v5.0** (rebuilt from the Geofabrik extracts, in progress), photos **v4.0**,
Assessment **v2.0** and the Geofabrik extracts **v1.3**, each tagged on the Hub once reviewed; the Assessment scores
were computed on Corpus v2.2 and photos v2.0, as its card says.
All heavy computation runs on [Grid'5000](https://www.grid5000.fr). Each package's `docs/status.md` says what is
done and what is next; open items are GitHub issues labelled `pending`.

## Layout

```
packages/<name>/       a package: pyproject.toml, uv.lock, src, tests, docs, scripts, Makefile
.github/workflows/     one set of workflows; CI checks the packages a change touches
Makefile               make check runs every package's checks and the workflow checks
docs/                  the landing page of the documentation site and its assets
```

Each package keeps its own `uv.lock`: their dependencies can't share one environment (SGLang, which the corpus
labelling uses, needs an older `huggingface-hub` than the assessment). The three dataset packages depend on
`packages/common` by path, so a change to common lands with the changes it needs, in one pull request.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/GeoReSeT.git
cd GeoReSeT/packages/corpus   # or assessment, photos, common
uv sync
make check
```

Every package is held to the same bar: ruff, ty, deptry, tests first, 100% line and branch coverage, a CRAP
score below 6, nightly mutation testing, strict docs builds and, for the datasets, frozen card skeletons. How to
report a problem and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## History

The four packages were separate repositories until December 2026: `GeoReSeT-Corpus` (this repository, renamed),
`GeoReSeT-Corpus-Assessment`, `GeoReSeT-geotagged-photos` and `GeoReSeT-common`. Their full histories were
merged here with every commit kept, so a commit that a dataset card or a `code_commit` column names resolves at
`https://github.com/NoeFlandre/GeoReSeT/commit/<sha>`. The ten earlier repositories behind the datasets (source
fetchers, the polygon extraction, benchmarks, the gold set, the first labelling pipeline, translation, the
iNaturalist filter) were merged the same way: [PROVENANCE.md](PROVENANCE.md) says what each one produced and where
to read it as it ran.

## Citation

Each package has a `CITATION.cff`; cite the package whose code or dataset you use.

## License

MIT, see [LICENSE](LICENSE). The datasets have their own licences, given on their cards.
