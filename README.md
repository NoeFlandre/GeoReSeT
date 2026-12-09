# GeoReSeT-common

[![CI](https://github.com/NoeFlandre/GeoReSeT-common/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFlandre/GeoReSeT-common/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://noeflandre.github.io/GeoReSeT-common/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The code and tooling that the GeoReSeT repositories share, written once:
[GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus),
[GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) and
[GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos).
It supports Python 3.11 and later.

| Module | What it does | Dependencies |
|---|---|---|
| `georeset_common.retry` | Retry a Hub or HTTP call while its failure is transient (no answer, 429, 5xx), `Retry-After` first | stdlib |
| `georeset_common.abaca` | Grid'5000 abaca helpers: GPU placement, quota, scratch, shards, pacing ([docs](docs/abaca.md)) | stdlib |
| `georeset_common.sync` | Write the shared files (`image.sh`, `abaca.md`, `mkdocs.base.yml`, the Spaces' `encoder.py`) into a repository; `--check` in CI | stdlib |
| `georeset_common.log` | `say()`: one UTC-timestamped progress line per job step; one OAR log folder per repository, `~/georeset-logs/<repo>/`, pruned after 30 days by `python -m georeset_common.log prune` | stdlib |
| `georeset_common.tracking` | Log a long job's progress to Trackio when `GEORESET_TRACKIO` names a Space; a no-op otherwise, and never fails the job | `[tracking]` extra |
| `georeset_common.crap` | Fail when a function's CRAP score reaches a threshold, except the functions frozen when a repository adopted the gate | `[tools]` extra |
| `georeset_common.mutation` | Fail when the mutation score falls below a floor that only goes up | `[tools]` extra |
| `georeset_common.card_check` | Check that a dataset card on the Hub, its code snippets included, matches the dataset's files and, with `--skeleton`, its frozen structure | `[tools]` extra |
| `georeset_common.skeleton` | Lock a dataset card's structure (headings, table columns) in a snapshot, and check that every table and figure has an intro and a `*Table:*`/`*Figure:*` caption | stdlib |

## Use

Each repository pins a release tag as a uv git dependency, and the `[tools]` extra in its dev group:

```toml
[project]
dependencies = ["georeset-common"]

[dependency-groups]
dev = ["georeset-common[tools]"]

[tool.uv.sources]
georeset-common = { git = "https://github.com/NoeFlandre/GeoReSeT-common", tag = "v0.9.0" }

[tool.georeset-common.files]
"scripts/g5k/image.sh" = "image.sh"
"docs/abaca.md" = "abaca.md"
"mkdocs.base.yml" = "mkdocs.base.yml"
```

Then `uv run python -m georeset_common.sync` writes the shared files, and CI runs it with `--check`.
To change shared code, change it here, release a new tag, then bump the tag in each repository.

## Development

```bash
uv sync
make check   # ruff, typos, zizmor, ty, vulture, pylint duplicates, deptry, pytest at 100% coverage, CRAP < 6, docs
make mutate  # mutation testing, run every night by the Mutation workflow
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [development notes](docs/development.md).

## License

MIT, see [LICENSE](LICENSE).
