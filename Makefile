.PHONY: sync format check lint shared spelling workflows imports deps dead-code duplicates type test crap mutate card space docs hero run

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap space docs  ## Everything CI runs

lint: shared spelling workflows dead-code duplicates imports deps
	uv run ruff format --check .
	uv run ruff check .

shared:  ## The files shared with the other GeoReSeT repositories match the pinned GeoReSeT-common
	uv run python -m georeset_common.sync --check

spelling:  ## Typos in code, docs and comments
	uv run typos

workflows:  ## The GitHub Actions workflows: least privilege, no persisted credentials (zizmor)
	uv run zizmor --offline --quiet .github/workflows

imports:  ## Import boundaries: layers, no cycles (the contracts in pyproject.toml)
	uv run lint-imports

deps:  ## Every import declared, every dependency used
	uv run deptry src

dead-code:  ## Unused code, then code only the tests use
	uv run vulture
	uv run vulture src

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

# Mutation testing: too slow for every pull request, so the Mutation workflow runs it every night. The floor
# only goes up: raise it when the gate says the score has moved a point above it.
MUTATION_FLOOR := 0.95
mutate:
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run mutmut run --max-children 4  # macOS: forked children may touch Objective-C
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m georeset_common.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

# The dataset card's promises about the Hub files (configs, documented columns) and its frozen structure
# (templates/card.skeleton); the Card workflow runs it every night.
DATASET := NoeFlandre/GeoReSeT-Corpus
card:
	uv run python -m georeset_common.card_check $(DATASET) --skeleton src/georeset/publish/templates/card.skeleton

# The Space in space/ has its own environment (space/.venv: Python 3.12, Gradio) and the same checks.
space:
	env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON $(MAKE) -C space check

docs:
	uv run mkdocs build --strict

# The pipeline drawing at the top of the dataset card (Node, rough.js): test it and render src/georeset/publish/assets/hero.png.
hero:
	cd tools/hero && npm ci && npm test && npm run build

run:  ## Download, build, write the card and publish to the Hub
	uv run georeset run --publish
