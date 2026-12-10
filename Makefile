.PHONY: sync format check lint shared spelling workflows dead-code duplicates deps type test crap mutate docs

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap docs  ## Everything CI runs

lint: shared spelling workflows dead-code duplicates deps
	uv run ruff format --check .
	uv run ruff check .

shared:  ## The files shared with the other GeoReSeT repositories match GeoReSeT-common
	uv run python -m georeset_common.sync --check

spelling:  ## Typos in code, docs and comments
	uv run typos

workflows:  ## The GitHub Actions workflows: least privilege, no persisted credentials (zizmor)
	uv run zizmor --offline --quiet .github/workflows

deps:  ## Every import declared, every dependency used
	uv run deptry src

dead-code:  ## Unused code. A library's API is used by the GeoReSeT repositories, so the tests count as users.
	uv run vulture

# Four processes find the same duplicates in about half the time (GitHub's runners have 4 vCPUs; -j 0 did not
# parallelise in a container).
duplicates:
	uv run pylint --disable=all --enable=duplicate-code --jobs=4 src tests

type:
	uv run ty check --error-on-warning src tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json

crap: test
	uv run python -m georeset_common.crap coverage.json 6

# Mutation testing: the Mutation workflow runs it every night. The floor only goes up: raise it when the gate
# says the score has moved a point above it.
MUTATION_FLOOR := 0.0
mutate:
	uv run mutmut run --max-children 4
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m georeset_common.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

docs:
	uv run mkdocs build --strict
