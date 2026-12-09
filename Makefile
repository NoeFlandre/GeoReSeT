# The same targets as every GeoReSeT repository: `make check` runs everything the CI quality job runs.
# GeoReSeT-common needs Python 3.13 and this project runs on 3.12, so its tools run in their own environment
# through uvx, at the tag below.
SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c

# The Hugging Face dataset repository every publishing target confirms against.
REPO_ID := NoeFlandre/osm-polygon-description-tag
# Coverage flags shared by `test` and `mutation-contexts`, so the two cannot drift.
COVERAGE_FLAGS := --cov=osm_polygon_description_tag --cov=scripts --cov-branch
MUTATION := uv run python -m scripts.run_mutation_gate --max-children 8 --coverage-file data-root/.tmp/.coverage-ctx
MUTATION_SCORE := uv run python scripts/check_mutation_score.py --mutants-root mutants \
	--output reports/mutation-summary.json --minimum-score 100

.PHONY: sync format check lint lock shared spelling workflows shell dead-code duplicates deps type test crap \
	audit build docs smoke bench bench-save bench-compare test-integration test-acceptance mutation-contexts \
	mutate mutation-shard mutation-scope card release-stats-dry-run release-stats run-and-publish docker-build \
	docker-help docker-test docker-check docker-run

sync:
	uv sync --frozen

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap audit build docs smoke  ## Everything the CI quality job runs

lint: lock shared spelling workflows shell dead-code duplicates deps
	uv run ruff format --check .
	uv run ruff check .

lock:  ## uv.lock matches pyproject.toml
	uv lock --check

shared:  ## The files shared with the other GeoReSeT repositories match the pinned GeoReSeT-common
	uv run python -m georeset_common.sync --check

spelling:  ## Typos in code, docs and comments
	uv run typos

workflows:  ## The GitHub Actions workflows: least privilege, no persisted credentials (zizmor)
	uv run zizmor --offline --quiet .github/workflows

shell:  ## Every shell script
	git ls-files -z -- '*.sh' | xargs -0 uvx --from shellcheck-py==0.10.0.1 shellcheck

dead-code:  ## Unused code, then code only the tests use
	uv run vulture
	uv run vulture src scripts

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests scripts

deps:  ## Every import declared, every dependency used
	uv run deptry src

type:
	uv run ty check --error-on-warning src tests scripts

test:  ## The whole suite, sharded across cores, with coverage
	mkdir -p reports
	uv run pytest -n auto $(COVERAGE_FLAGS) --cov-report=term-missing --cov-report=json:reports/coverage.json

## CRAP < 6 for every function, nested ones included, over the coverage of `make test` (CI restores it from the
## quality job instead of running the suite again).
crap:
	test -f reports/coverage.json
	uv run radon cc src/osm_polygon_description_tag scripts -s -j > reports/radon.json
	uv run python scripts/quality_metrics.py crap --coverage-json reports/coverage.json \
		--radon-json reports/radon.json --output reports/crap.json --markdown-output reports/crap.md
	uv run python scripts/quality_metrics.py check --report reports/crap.json --max-crap-score 6

audit:  ## No locked dependency with a known vulnerability (the ignore list is in the script)
	scripts/audit_locked_dependencies.sh

build:
	uv build

docs:
	uv run mkdocs build --strict --site-dir /tmp/osm-polygon-description-tag-site

smoke:  ## The CLI starts and its entry points answer
	uv run osm-polygon-description-tag --help
	uv run osm-polygon-description-tag run-and-publish --help

bench:  ## Time the per-feature transform (benchmarks/ is not part of the normal test run)
	uv run pytest benchmarks -q --no-cov -p no:cacheprovider

bench-save:  ## Save a baseline named NAME (default base)
	uv run pytest benchmarks -q --no-cov -p no:cacheprovider --benchmark-save=$(or $(NAME),base)

bench-compare:  ## Fail if the mean is more than 50% slower than the saved baseline
	uv run pytest benchmarks -q --no-cov -p no:cacheprovider --benchmark-compare --benchmark-compare-fail=mean:50%

test-integration:
	uv run pytest tests/integration -q

test-acceptance:  ## Public user workflows with real local tools; network and Hub access stay hermetic
	uv run pytest tests/acceptance -m acceptance -q

## Record which tests cover which functions; the mutation gate turns this into the exact covering-test set per
## function, which keeps it fast. It runs across processes: each worker starts with fresh module state, so a lazily
## imported name is re-resolved and gains the covering tests that one process would shadow.
## TMPDIR is inherited from the caller and must stay outside the repository.
mutation-contexts:
	mkdir -p data-root/.tmp
	COVERAGE_FILE="$$PWD/data-root/.tmp/.coverage-ctx" uv run pytest -q -p no:cacheprovider -n auto \
		--cov=osm_polygon_description_tag --cov-branch --cov-context=test --cov-report=

mutate: mutation-contexts  ## The all-source mutation gate; mutmut resumes from its ignored cache
	mkdir -p reports
	$(MUTATION)
	$(MUTATION_SCORE)

## One shard of the all-source gate, against contexts that already exist. SCOPE_FILE lists the files the shard
## scores; MUTATE_FILE adds the canary module mutmut's forced-fail probe needs. Every shard requires 100 %, so the
## shards together are exactly the all-source gate.
mutation-shard:
	test -f "$(SCOPE_FILE)"
	test -f "$(MUTATE_FILE)"
	test -f data-root/.tmp/.coverage-ctx
	mkdir -p reports
	$(MUTATION) --only-mutate-file "$(MUTATE_FILE)"
	$(MUTATION_SCORE) --scope-file "$(SCOPE_FILE)"

## The strict gate for the exact source lines a pull request changed (SCOPE_FILE is their unified diff). Tests come
## from the coverage map, not from the test files the branch touches: fewer runs, and no false survivor.
mutation-scope: mutation-contexts
	test -f "$(SCOPE_FILE)"
	mkdir -p reports
	$(MUTATION) --changed-lines-file "$(SCOPE_FILE)"
	$(MUTATION_SCORE)

card:  ## The Hub card's promises about its files, and its frozen structure (_data/card.skeleton); nightly in Card
	uv run python -m georeset_common.card_check $(REPO_ID) --skeleton src/osm_polygon_description_tag/_data/card.skeleton

release-stats-dry-run:  ## Compute and validate the dataset card and statistics report without uploading
	uv run osm-polygon-description-tag release-stats --confirm-repo $(REPO_ID)

release-stats:  ## Compute, validate, publish and verify only the card and statistics report
	uv run osm-polygon-description-tag release-stats --confirm-repo $(REPO_ID) --apply

## Run and publish locally. Roots come from OSM_POLYGON_SOURCE_ROOT and OSM_POLYGON_DATA_ROOT, or pass them in ARGS:
## `make run-and-publish ARGS="--source-root /path/to/pbfs --data-root /path/to/data-root"`.
run-and-publish:
	uv run osm-polygon-description-tag run-and-publish --confirm-repo $(REPO_ID) $(ARGS)

docker-build:  ## The minimal non-root runtime image; this does not touch data
	docker build --target runtime --tag osm-polygon-description-tag:local .

docker-help: docker-build
	docker run --rm osm-polygon-description-tag:local --help

docker-test:  ## The test suite in the development image
	docker build --target development --tag osm-polygon-description-tag:dev .
	docker run --rm osm-polygon-description-tag:dev

docker-check:  ## Tests, lint and types in the development image
	docker build --target development --tag osm-polygon-description-tag:dev .
	docker run --rm osm-polygon-description-tag:dev bash -lc \
		'uv run pytest -q && uv run ruff format --check . && uv run ruff check . && uv run ty check'

## The stoppable, resumable workflow for DATA_ROOT; raw input is read-only and state stays under DATA_ROOT.
docker-run: docker-build
	docker run --rm -it \
		--user "$$(id -u):$$(id -g)" \
		--env HOME=/tmp \
		--mount "type=bind,src=$(DATA_ROOT),dst=/data" \
		--mount "type=bind,src=$(DATA_ROOT)/raw,dst=/source,readonly" \
		--env HF_TOKEN \
		osm-polygon-description-tag:local \
		run-and-publish \
		--source-root /source \
		--data-root /data \
		--confirm-repo $(REPO_ID)
