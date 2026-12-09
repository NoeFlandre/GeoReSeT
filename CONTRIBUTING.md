# Contributing

Thank you for your help. This repository builds a public dataset. Its quality
gates are strict. This page lists the gates. Use them locally to avoid failures
in CI. [docs/development.md](docs/development.md) has the full detail.

## Setup

```bash
uv sync --locked
uvx pre-commit install
```

The tests never read a real PBF root. They never contact Hugging Face.

## Before you open a pull request

| Gate | Run locally | Rule |
| --- | --- | --- |
| Lint | `make lint` | Ruff, typos, zizmor, shellcheck, vulture, duplicates and deptry have no findings outside the frozen debt in `pyproject.toml` |
| Types | `make type` | `ty` with every rule an error, over `src/`, `tests/` and `scripts/` |
| Tests and coverage | `make test` | The full suite passes with warnings as errors. Total coverage meets `fail_under` in `pyproject.toml` |
| Complexity (CRAP) | `make crap` | Each function, nested ones included, scores less than 6 |
| Mutation | `make mutation-scope SCOPE_FILE=<changed-lines file>` ([how](docs/development.md)) | The tests kill each mutant on the lines that you change |
| Docs | `make docs` | The build gives no warnings |
| All gates except mutation | `make check` | It also runs the audit, the build and the CLI smoke test |

Write the failing test first. Then make the change. Use one issue for each
commit. Add the reference (`Closes #NN`) to the commit or to the pull request.

## Commits

Start the message with a short conventional prefix (`fix:`, `perf:`, `test:`,
`docs:`, `ci:`, `build:`, `refactor:`). Explain *why* in the body. Add an entry
under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for each change that the
user can see.

## Reporting a vulnerability

Do not open a public issue. Refer to [SECURITY.md](SECURITY.md).
