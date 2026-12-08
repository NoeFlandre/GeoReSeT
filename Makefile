.PHONY: card sync format check lint imports deps dead-code duplicates type test crap mutate space docs hero copies

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type crap space docs

lint: imports deps dead-code duplicates
	uv run ruff format --check .
	uv run ruff check .

imports:  ## The architecture: layers, no cycles, the Hub and the GPU libraries where they belong
	uv run lint-imports

deps:  ## Every import declared, every declared dependency used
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
MUTATION_FLOOR := 0.73
mutate:
	uv run mutmut run --max-children 4
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m tools.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

# The Space in space/ has its own environment (space/.venv: Python 3.12, Gradio) and the same checks.
space:
	env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON $(MAKE) -C space check

docs:
	uv run mkdocs build --strict

# The pipeline drawing at the top of the dataset card (Node, rough.js): test it and render dataset/assets/pipeline.png.
hero:
	cd tools/hero && npm ci && npm test && npm run build

# The dataset card's promises about the Hub files (configs, documented columns); the Card workflow runs it
# every night.
DATASET := NoeFlandre/GeoReSeT-geotagged-photos
card:
	uv run python -m tools.card_check $(DATASET)

# Files copied from GeoReSeT-Corpus (here=there). `make copies` checks that each still matches Corpus main, once
# both are formatted alike; CI runs it. Change them in GeoReSeT-Corpus first, then copy them here.
CORPUS_RAW := https://raw.githubusercontent.com/NoeFlandre/GeoReSeT-Corpus/main
COPY := /tmp/georeset-copy
copies:
	@set -e; for pair in $(COPIES); do \
	  here=$${pair%%=*}; there=$${pair#*=}; \
	  curl -fsSL "$(CORPUS_RAW)/$$there" > $(COPY).there; cp "$$here" $(COPY).here; \
	  case "$$here" in *.py) for side in there here; do \
	    uv run ruff format -q --line-length 110 --stdin-filename x.py - < $(COPY).$$side > $(COPY).$$side.py; \
	    cp $(COPY).$$side.py $(COPY).$$side; done;; esac; \
	  diff -u --label "GeoReSeT-Corpus/$$there" --label "$$here" $(COPY).there $(COPY).here; \
	done; echo "copies match GeoReSeT-Corpus main"
COPIES := src/georeset_photos/retry.py=src/georeset/retry.py tools/abaca.py=tools/abaca.py tools/crap.py=tools/crap.py tests/tools/test_abaca.py=tests/tools/test_abaca.py tests/tools/test_crap.py=tests/tools/test_crap.py docs/abaca.md=docs/abaca.md space/photos_explorer/encoder.py=space/explorer/encoder.py scripts/g5k/image.sh=scripts/g5k/image.sh tests/scripts/test_image_sh.py=tests/scripts/test_image_sh.py tools/mutation.py=tools/mutation.py tests/tools/test_mutation.py=tests/tools/test_mutation.py tools/card_check.py=tools/card_check.py tests/tools/test_card_check.py=tests/tools/test_card_check.py
