# Contributing to filter-osm-datasets-llms-landuse

Thanks for your interest. Bug reports, fixes and ideas are welcome.

## Reporting a problem

- **Code**: open an [issue](https://github.com/NoeFlandre/filter-osm-datasets-llms-landuse/issues/new/choose) with the bug or feature form.
- **Security**: do not open a public issue; follow [SECURITY.md](SECURITY.md).

## Setting up

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/filter-osm-datasets-llms-landuse.git
cd filter-osm-datasets-llms-landuse
uv sync
make check
```

`make check` runs everything CI runs. It must pass before a pull request is merged.

## Making a change

1. Branch from `main` with a short-lived branch.
2. Write a failing test first, then the code that makes it pass.
3. Keep functions small: ruff, ty, the coverage floor and a CRAP score below 6 are enforced. The findings of
   the code written before the repository joined the GeoReSeT rules are frozen per file ("Frozen debt" in
   `pyproject.toml`): new code gets no entry, and a fix deletes the entry it makes obsolete.
4. Document every public module, class and function with a docstring.
5. Record a decision someone would otherwise undo in `docs/adr/`, and a known weakness in `docs/tech-debt.md`.
6. Every bug gets a permanent test: first a test that fails because of the bug, then the fix. The test
   stays, so the bug cannot come back.
7. Run `make check`, then open a pull request against `main`. Fill in the template.

Pull requests are squash-merged, so the title becomes the commit message and the line in the release
notes. Write it in the imperative, as a sentence: "Retry the legend download on server errors".

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
