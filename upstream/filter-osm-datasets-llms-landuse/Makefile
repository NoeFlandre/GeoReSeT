# The same targets as every GeoReSeT repository: `make check` runs everything CI runs.
# GeoReSeT-common's tools come from the locked dev environment.
HYPOTHESIS_PROFILE ?= ci
export HYPOTHESIS_PROFILE

.PHONY: sync format check lint shared spelling workflows shell imports deps dead-code duplicates type test crap smoke card mutate docs

sync:
	uv sync --extra tokenize --extra map

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap smoke docs  ## Everything CI runs

lint: shared spelling workflows shell dead-code duplicates imports deps
	uv run ruff format --check .
	uv run ruff check .

shared:  ## The files shared with the other GeoReSeT repositories match the pinned GeoReSeT-common
	uv run python -m georeset_common.sync --check

spelling:  ## Typos in code, docs and comments
	uv run typos

workflows:  ## The GitHub Actions workflows: least privilege, no persisted credentials (zizmor)
	uv run zizmor --offline --quiet .github/workflows

shell:  ## The job scripts
	shellcheck scripts/node_job.sh scripts/ops/*.sh

imports:  ## Import boundaries: layers, no cycles (the contracts in pyproject.toml)
	uv run lint-imports

deps:  ## Every import declared, every dependency used
	uv run deptry src

dead-code:  ## Unused code, then code only the tests use
	uv run vulture
	uv run vulture src

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests

type:
	uv run ty check --error-on-warning src tests

test:  ## Unit, property, acceptance and architecture tests, with coverage
	uv run pytest --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json

crap: test  ## CRAP < 6 for every function except the frozen ones (crap-frozen.txt), whose list only shrinks
	uv run python -m georeset_common.crap coverage.json 6 crap-frozen.txt

smoke:  ## The CLI runs
	uv run luf version
	uv run luf fingerprint --json

# Mutation testing: the Mutation workflow runs it every night on the paths in [tool.mutmut] source_paths.
# The floor only goes up: raise it when the gate says the score has moved a point above it.
MUTATION_FLOOR := 0.0
card:  ## The three Hub cards' promises about their files, and their frozen structure; nightly in Card
	for dataset in osm-polygon-description-tag osm-polygon-website-tag osm-polygon-wikidata-and-wikipedia; do \
		uv run python -m georeset_common.card_check NoeFlandre/$$dataset-landuse \
			--skeleton src/landuse_filter/data/card_skeletons/$$dataset-landuse.skeleton || exit 1; \
	done

mutate:
	uv run mutmut run --max-children 4
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m georeset_common.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

docs:
	uv run mkdocs build --strict
