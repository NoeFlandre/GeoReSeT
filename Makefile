.PHONY: card sync format check lint dead-code duplicates imports deps type test crap mutate docs run hero space

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap space docs  ## Everything CI runs

lint: dead-code duplicates imports deps
	uv run ruff format --check .
	uv run ruff check .

imports:  ## Import boundaries: layers, no cycles (the contracts in pyproject.toml)
	uv run lint-imports

deps:  ## Every import declared, every dependency used
	uv run deptry src

dead-code:  ## Unused code, then code only the tests use
	uv run vulture
	uv run vulture src tools

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests tools

type:
	uv run ty check --error-on-warning src tools tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run python -m tools.crap coverage.json 6

# Mutation testing: too slow for every pull request, so the Mutation workflow runs it every night. The floor
# only goes up: raise it when the gate says the score has moved a point above it.
MUTATION_FLOOR := 0.91
mutate:
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run mutmut run --max-children 4  # macOS: forked children may touch Objective-C
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m tools.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

# The dataset card's promises about the Hub files (configs, documented columns); the Card workflow runs it
# every night.
DATASET := NoeFlandre/GeoReSeT-Corpus
card:
	uv run python -m tools.card_check $(DATASET)

# The Space in space/ has its own environment (space/.venv: Python 3.12, Gradio) and the same checks.
space:
	env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON $(MAKE) -C space check

docs:
	uv run mkdocs build --strict

run:  ## Download, build, write the card and publish to the Hub
	uv run georeset run --publish

# The pipeline drawing at the top of the dataset card (Node, rough.js): test it and render src/georeset/publish/assets/hero.png.
hero:
	cd tools/hero && npm ci && npm test && npm run build
