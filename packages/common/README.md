# georeset-common

[![CI](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFlandre/GeoReSeT/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://noeflandre.github.io/GeoReSeT/common/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The code and tooling that the GeoReSeT packages share, written once:
[`packages/corpus`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/corpus),
[`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos).
It supports Python 3.11 and later.

| Module | What it does | Dependencies |
|---|---|---|
| `georeset_common.retry` | Retry a Hub or HTTP call while its failure is transient (no answer, 429, 5xx), `Retry-After` first | stdlib |
| `georeset_common.files` | `replacing(path)`: write a file beside it, then swap it in whole, or drop it if the block fails | stdlib |
| `georeset_common.abaca` | Grid'5000 abaca helpers: GPU placement, quota, scratch, shards, pacing ([docs](docs/abaca.md)) | stdlib |
| `georeset_common.dispatch` | Keep one-hour GPU jobs running on free Grid'5000 GPUs, within the usage policy, until a project reports nothing pending ([docs](docs/dispatch.md)); formerly `g5k-dispatch` | stdlib |
| `georeset_common.log` | `say()`: one UTC-timestamped progress line per job step; one OAR log folder per package, `~/georeset-logs/<name>/`, pruned after 30 days by `python -m georeset_common.log prune` | stdlib |
| `georeset_common.tracking` | Log a long job's progress to Trackio when `GEORESET_TRACKIO` names a Space; a no-op otherwise, and never fails the job | `[tracking]` extra |
| `georeset_common.crap` | Fail when a function's CRAP score reaches a threshold, except the functions frozen when a package adopted the gate | `[tools]` extra |
| `georeset_common.mutation` | Fail when the mutation score falls below a floor that only goes up | `[tools]` extra |
| `georeset_common.card_check` | Check that a dataset card on the Hub, its code snippets included, matches the dataset's files and, with `--skeleton`, its frozen structure | `[tools]` extra |
| `georeset_common.skeleton` | Lock a dataset card's structure (headings, table columns) in a snapshot, and check that every table and figure has an intro and a `*Table:*`/`*Figure:*` caption | stdlib |
| `georeset_common.world` | The geometry of the world maps: Natural Earth land (shipped) and its H3 cells, the Equal Earth projection, H3 cell outlines split at ±180° | `[maps]` extra |
| `georeset_common.worldmap` | The one look of every static map of the datasets: paper, grey land, one blue ramp (counts in log bins), a quiet key and caption | `[maps]` extra |

## Use

Each package of the monorepo depends on it by path, and takes the `[tools]` extra in its dev group:

```toml
[project]
dependencies = ["georeset-common"]

[dependency-groups]
dev = ["georeset-common[tools]"]

[tool.uv.sources]
georeset-common = { path = "../common", editable = true }
```

The files every package holds the same (`image.sh`, `abaca.md`, the Spaces' `encoder.py`) are kept once, in
`shared/` and `docs/`, and each package links to them; each `mkdocs.yml` starts with
`INHERIT: ../common/mkdocs.base.yml`. A change to common lands in the same pull request as the changes it
needs in the packages, and CI then checks every package.

## Development

```bash
uv sync
make check   # ruff, typos, ty, vulture, pylint duplicates, deptry, pytest at 100% coverage, CRAP < 6, docs
make mutate  # mutation testing, run every night by the Mutation workflow
```

See [CONTRIBUTING.md](../../CONTRIBUTING.md) and the [development notes](docs/development.md).

## License

MIT, see [LICENSE](LICENSE).
