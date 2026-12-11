# Development

The same toolchain and gates as the other GeoReSeT repositories: [uv](https://docs.astral.sh/uv/),
[ruff](https://docs.astral.sh/ruff/), [ty](https://docs.astral.sh/ty/), and tests first. The shared tools come from
[GeoReSeT-common](https://github.com/NoeFlandre/GeoReSeT-common).

| Gate | Command | Bar |
|---|---|---|
| Format and lint | `make lint` | ruff with every rule clean; no typo (typos); least-privilege workflows (zizmor); no dead code (vulture), no duplicates (pylint), every import declared (deptry); shared files match GeoReSeT-common |
| Types | `make type` | ty with every rule as an error |
| Tests | `make test` | line and branch coverage at or above `fail_under` (`pyproject.toml`), which only goes up |
| Function risk | `make crap` | every function CRAP < 6 |
| Mutation | `make mutate`, nightly | score at or above `MUTATION_FLOOR` (Makefile), which only goes up |
| Docs | `make docs` | `mkdocs build --strict` |
| Dataset card | `make card`, nightly (`.github/workflows/card.yml`) | every config of the card on the Hub matches files, every column its field tables name is in a Parquet file, and its headings and table columns match `src/xx_to_en/card.skeleton` (`georeset_common.card_check`) |
| Card structure | `make test` and `xx2en card` | the template renders the frozen structure of `src/xx_to_en/card.skeleton` with an intro and a caption for every table and figure (`georeset_common.skeleton.missing_legends`), and `xx2en card` refuses to upload a card that breaks either rule. Only generated numbers change between releases: a new section, heading or column rewrites the skeleton in the same pull request, with the reason (`uv run python -m georeset_common.skeleton write docs/dataset_card.md src/xx_to_en/card.skeleton`) |

`make check` runs them all, as CI does on every pull request.

## Frozen debt

The repository moved to this rule set on 2026-12-09. The ruff rules, ty rules and vulture names that its code broke
that day are listed per file in `pyproject.toml`, under "Frozen debt": new code meets the full bar, and the lists only
shrink. Fix a file, then delete its entry.
