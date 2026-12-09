# Contributing

Thank you for your help. This repository fetches untrusted websites and publishes a public dataset. Its quality gates are strict. This page lists the gates. Use it to pass the gates on your computer before CI runs them.

## Setup

```bash
uv sync --locked
uv run --locked pre-commit install
```

The tests are hermetic. They make no real network calls. They write nothing outside `tmp_path`. They do not contact Hugging Face.

## The gate tiers

| Tier | Run | What it runs |
| --- | --- | --- |
| 1 | `make focused` | Only the tests that the current diff can break |
| 2 | `make lint type focused` | Ruff, `ty`, then the focused tests (the pre-push hook) |
| 3 | `make check` | Lock check, Ruff, typos, zizmor, shellcheck, vulture, pylint duplicates, deptry, `ty`, the full suite with coverage, the CRAP gate (each function below 6), `pip-audit`, `uv build` and the docs |
| 4 | `make check docker-smoke` | `make check` and the container smoke test |

The code moved to the GeoReSeT rule set on 2026-12-09. The findings of the code written before are frozen per file ("Frozen debt" in `pyproject.toml`): new code gets no entry, and a fix deletes the entry it makes obsolete.

CI runs mutation testing in parallel with `make check`. It tests only the functions that a change touches. To reproduce it, run `make mutation-scope`. Your tests must kill each mutant on the changed code. One exception exists: a mutant that is already in [`docs/quality/mutation-baseline.txt`](docs/quality/mutation-baseline.txt). Do not add new names to that file. Remove only the names that your tests kill.

Property tests (`tests/**/test_*properties.py`, Hypothesis) get their budget from `HYPOTHESIS_PROFILE`:

- `dev` (the default): 50 examples.
- `ci`: 200 examples, derandomized.
- `mutation`: 25 examples.
- `nightly`: 2000 examples.

When a property test finds a counterexample, commit it as an `@example`.

## Rules for the code

- Write the failing test first. Then write the change.
- Send each URL from OSM through `web/web_fetch.py`. Do not bypass its checks for scheme, redirect, DNS/IP, timeout, or size.
- Keep the dependency boundaries in `tests/architecture/test_boundaries.py`. When the responsibility of a subpackage changes, update the README of the subpackage.
- Send credentials through `runtime.config.Settings`. Do not log `HF_TOKEN`.
- Style: use Ruff with a line length of 100. Add full type hints to each signature.

## Commits and pull requests

Make one commit for each issue. Start the message with a short conventional prefix (`fix:`, `perf:`, `test:`, `docs:`, `ci:`, `build:`, `refactor:`). Give the reason in the body. Reference the issue (`Closes #NN`). The pull request template has the checklist.

## Release

1. Increase `version` in `pyproject.toml`, `CITATION.cff` and the BibTeX in the README. A test checks that the three values are equal. Move the `[Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under the new version.
2. Merge the change to `main`. Then tag it: `git tag v1.2.3 && git push origin v1.2.3`.
3. The `release` workflow checks that the tag is equal to `v` and the pyproject version. It builds the sdist and the wheel. It attaches them to a GitHub Release.

## Report a vulnerability

Do not open a public issue. Read [SECURITY.md](SECURITY.md).

## Shared sentence-model capabilities

See [Shared SaT capabilities](docs/sat-capabilities.md) for ownership, offline pins,
cross-repository drift checks, and the reviewed update procedure.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
