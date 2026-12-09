# Development

The same toolchain and gates as the other GeoReSeT repositories: [uv](https://docs.astral.sh/uv/),
[ruff](https://docs.astral.sh/ruff/) with every rule, [ty](https://docs.astral.sh/ty/), and tests first.

| Gate | Command | Bar |
|---|---|---|
| Format and lint | `make lint` | ruff clean; no typo (typos); least-privilege workflows (zizmor); no dead code (vulture), no duplicates (pylint), every import declared (deptry) |
| Types | `make type` | ty, warnings as errors |
| Tests | `make test` | 100 % line and branch coverage |
| Function risk | `make crap` | every function CRAP < 6 |
| Mutation | `make mutate`, nightly | score at or above `MUTATION_FLOOR` (Makefile), which only goes up |
| Docs | `make docs` | `mkdocs build --strict` |

## Releasing

1. Bump `version` in `pyproject.toml` in a pull request; merge it.
2. Run the Release workflow on `main`: it tags `vX.Y.Z` and publishes the release.
3. In each repository, bump the tag in `[tool.uv.sources]`, run `uv lock` and
   `uv run python -m georeset_common.sync`, and open a pull request.
