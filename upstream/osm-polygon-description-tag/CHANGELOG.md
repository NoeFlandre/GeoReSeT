# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The version is
defined once, in `pyproject.toml`. `CITATION.cff` must have the same version.

## [Unreleased]

- The nightly Card workflow and `make card` are removed: the dataset moved to GeoReSeT-Corpus, whose card owner checks its card.
- Dataset card: its structure is frozen in `_data/card.skeleton`, and every Hub commit that carries `README.md` refuses a card that leaves it or holds a table or figure without an intro and a caption (GeoReSeT-common v0.8.0, now a dependency). A nightly Card workflow checks the Hub card. The card gains a takedown line, a Changelog section, and a legend for every table and figure; the hero now follows the title.
- Development: the same tooling and gates as every GeoReSeT repository. A Makefile replaces the justfile (`make check` is the CI gate); typos, zizmor, shellcheck, vulture, pylint duplicates and deptry join Ruff (every rule) and ty (every rule an error), with today's findings frozen per file in `pyproject.toml`. Warnings fail the tests; the coverage floor rises to 99%. `numpy` is now a declared dependency.
- License: the code is now under MIT (was Apache-2.0), like every GeoReSeT repository. The data stays under the ODbL.
- Read SaT model capabilities from a versioned, digest-checked offline reference.
  Preserve sentence-routing policy, runtime model pins, and historical fingerprints.

### Added

- `language grid run`: the multi-shard Grid'5000 driver is now part of the installed CLI. It was `scripts/run_language_grid.py` (#56).
- Different exit codes: 3 for environment, 4 for validation, 5 for publication (#56).
- `--version`, and `-v`/`-q`. They show DEBUG events, or only warnings and errors, on stderr. Each CLI option has help text. The main commands show an example (#55).

### Fixed

- Resuming an interrupted text migration records the rows the interrupted run dropped in `included_rows` and `rejections`. The manifest no longer overstates the rows (#160).
- Finalized-artifact validation rejects a manifest whose `included_rows` differs from its Parquet's row count. Only `validate` checked this before, so the deduplication, histogram and geography readers accepted stale counts (#160).
- The run log keeps events written after the log is closed or after a failed rotation. It no longer holds them in memory where they are never flushed (#159).
- A deduplication that fails before it records its staged state removes the staging directory under `.work/dedup/`, so no full copy of the rewritten Parquets stays on the data volume. A hard kill can still leave one. The next run removes each entry there that the state file does not name. An entry it cannot remove stays in place, and the run still completes (#152).
- `build-one` exits with code 3 when the requested source is not discovered.
  `validate` exits with code 4 when its data directory is missing (#135).
- Resolve exact 180° longitude ties consistently during antimeridian clipping (#113).
- Canonical selection puts null versions and timestamps last, matching DuckDB, and rejects malformed nonempty timestamps.
- The uploader retries on timeout messages in stderr. It keeps live output and a bounded error tail (#105).
- The private `typer._click` import is isolated. The declared `typer` minimum version now works (#71).
- The tool reports preflight timeouts and OS errors as `PreflightError` (#70).

### Changed

- `collect_stats` and `generate_dataset_docs` no longer accept the ignored `clock` argument (#127).
- The language workflow modules moved under `workflow/`: `grid_transport`, `grid_workflow`, `language_workflow` and `publication_workflow` are now imported from there. The command-line behaviour is unchanged (#127).
- The CLI imports matplotlib only when it draws a chart (#84).
- The transform step orients each geometry one time for each record (#85).
- H3 density counts rank unique rows in one pass (#82).
- The roots come from `--source-root`/`--data-root` or `OSM_POLYGON_SOURCE_ROOT`/`OSM_POLYGON_DATA_ROOT`. There are no machine-specific defaults (#69).
- The README and the docs use portable paths. They describe install, usage, outputs, and configuration (#67).

### Quality

- Ruff also enforces C4, PIE, RET, PERF, PLW, ARG, BLE, DTZ, PTH, T20, N, ERA, and PGH (#59).
- CI runs a smoke test on the built wheel in a clean venv (#74).
- The CRAP gate scores closures. It reports unmatched coverage (#76).
- Coverage, the CRAP gate (#77), and `ty` (#72) measure `scripts/`.
- Deterministic Hypothesis profiles for CI and mutation testing (#78).
- One source for the version, this changelog, and a release workflow that a tag starts (#73).

## [0.1.0]

- First public version.
