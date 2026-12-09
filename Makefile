# The same targets as every GeoReSeT repository: `make check` runs what CI runs, stage by stage, and stops at the
# first failure. GeoReSeT-common's tools come from the locked dev environment.
SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c

# Caches, reports and temporary files live outside the checkout, so a slow or external volume holding the
# repository never sits on the hot path. Override QUALITY_RUNTIME_DIR to move them.
QUALITY_RUNTIME_DIR ?= ../quality-runtime
# Not $(abspath): it splits a path holding spaces.
QUALITY_RUNTIME_PATH := $(if $(filter /%,$(QUALITY_RUNTIME_DIR)),$(QUALITY_RUNTIME_DIR),$(CURDIR)/$(QUALITY_RUNTIME_DIR))
export QUALITY_REPORT_DIR ?= $(QUALITY_RUNTIME_PATH)/reports
export QUALITY_CACHE_DIR ?= $(QUALITY_RUNTIME_PATH)/cache
export QUALITY_TMP_DIR ?= $(QUALITY_RUNTIME_PATH)/tmp
export UV_CACHE_DIR ?= $(QUALITY_CACHE_DIR)/uv-cache
export RUFF_CACHE_DIR ?= $(QUALITY_CACHE_DIR)/ruff
export HYPOTHESIS_STORAGE_DIRECTORY ?= $(QUALITY_CACHE_DIR)/hypothesis
export MPLCONFIGDIR ?= $(QUALITY_CACHE_DIR)/matplotlib
export UV_PYTHON_INSTALL_DIR ?= $(QUALITY_CACHE_DIR)/python
export TMPDIR := $(QUALITY_TMP_DIR)

# Per-file line-coverage floor in percent; the aggregate floor is `fail_under` in pyproject.toml. This one stops a
# healthy total from hiding a module with almost no coverage (docs/development.md explains both).
COVERAGE_LINE_FLOOR := 85
CRAP_FLAGS := --maximum 6 --max-complexity 5 --min-coverage 0.8 --min-coverage-complexity 3
MUTMUT_MAX_CHILDREN ?= 2
PYTEST := uv run python -m pytest -p no:cacheprovider

.PHONY: check quality-runtime sync format lint shared spelling workflows dead-code duplicates deps type baseline \
	test coverage-floor architecture crap mutate smoke diff-review preprocessing-check preprocessing-package-smoke \
	package-smoke build docs audit bench bench-json bench-compare property-tests acceptance-tests \
	card release-stats-dry-run release-stats trackio docker-build docker-help docker-test docker-check docker-run

## The completion gate, in order: everything CI runs.
check: baseline lint type test coverage-floor architecture crap mutate smoke diff-review

quality-runtime:
	@mkdir -p "$(QUALITY_RUNTIME_PATH)" "$(QUALITY_REPORT_DIR)" "$(QUALITY_CACHE_DIR)" "$(QUALITY_TMP_DIR)"

sync: quality-runtime
	uv sync --frozen

format: quality-runtime
	uv run ruff format .
	uv run ruff check --fix .

lint: quality-runtime shared spelling workflows dead-code duplicates deps
	uv run ruff format --check .
	uv run ruff check .

shared:  ## The files shared with the other GeoReSeT repositories match the pinned GeoReSeT-common
	uv run python -m georeset_common.sync --check

spelling:  ## Typos in code, docs and comments
	uv run typos

workflows:  ## The GitHub Actions workflows: least privilege, no persisted credentials (zizmor)
	uv run zizmor --offline --quiet .github/workflows

dead-code:  ## Unused code, then code only the tests use
	uv run vulture
	uv run vulture src scripts

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests scripts

deps:  ## Every import declared, every dependency used
	uv run deptry src

type: quality-runtime
	uv run ty check --error-on-warning src tests scripts

## The un-instrumented full run also enforces the per-test time budget: coverage tracing inflates durations
## several-fold, so the budget is measured here.
baseline: quality-runtime
	uv sync --frozen
	$(PYTEST) --no-cov --basetemp="$(TMPDIR)/baseline-pytest" -q -n auto --dist loadfile --durations=20 \
		--junitxml="$(QUALITY_REPORT_DIR)/junit.xml"
	uv run python scripts/quality/slow_tests.py --junit-xml "$(QUALITY_REPORT_DIR)/junit.xml" --budget 3

## The one coverage run over all of tests/.
test: quality-runtime
	COVERAGE_FILE="$(QUALITY_REPORT_DIR)/coverage-tests" $(PYTEST) --cov --cov-report=term-missing \
		--cov-report="json:$(QUALITY_REPORT_DIR)/coverage.json" --basetemp="$(TMPDIR)/tests-pytest" -q -n auto \
		--dist loadfile

## Per-file line-coverage floor over the coverage of `make test`.
coverage-floor: quality-runtime
	@test -s "$(QUALITY_REPORT_DIR)/coverage.json" || { echo "Run make test first." >&2; exit 1; }
	uv run python scripts/quality/coverage_floor.py --coverage "$(QUALITY_REPORT_DIR)/coverage.json" \
		--minimum $(COVERAGE_LINE_FLOOR)

architecture: quality-runtime build docs package-smoke preprocessing-check
	uv run python scripts/quality/architecture.py
	uv run python scripts/quality/architecture.py \
		--source-root preprocessing/src/osm_polygon_wikidata_only_preprocessing \
		--package osm_polygon_wikidata_only_preprocessing

## CRAP < 6, complexity <= 5, and 80 % coverage from complexity 3, over the coverage of `make test` and of the
## nested preprocessing project. A radon path missing from the coverage report is an error.
crap: quality-runtime
	@test -s "$(QUALITY_REPORT_DIR)/coverage.json" || { echo "Run make test first." >&2; exit 1; }
	@test -s "$(QUALITY_REPORT_DIR)/preprocessing-coverage.json" || { echo "Run make preprocessing-check first." >&2; exit 1; }
	uv run python -m radon cc --show-closures -j src scripts > "$(QUALITY_REPORT_DIR)/complexity.json"
	uv run python scripts/quality/crap_score.py --coverage "$(QUALITY_REPORT_DIR)/coverage.json" \
		--complexity "$(QUALITY_REPORT_DIR)/complexity.json" $(CRAP_FLAGS)
	cd preprocessing && uv run --project .. python -m radon cc --show-closures -j src \
		> "$(QUALITY_REPORT_DIR)/preprocessing-complexity.json"
	uv run python scripts/quality/crap_score.py --coverage "$(QUALITY_REPORT_DIR)/preprocessing-coverage.json" \
		--complexity "$(QUALITY_REPORT_DIR)/preprocessing-complexity.json" $(CRAP_FLAGS)

## The source-to-test mapping and collection are checked before mutmut runs. The gate refuses unreviewed
## survivors, timeouts and untested mutants; equivalents need exact source-bound reviews.
mutate:
	uv run python scripts/quality/mutation_scope.py --max-children "$(MUTMUT_MAX_CHILDREN)"
	uv run python scripts/quality/mutation_scope.py results --all=true \
		| uv run python -m scripts.quality.mutation_gate --equivalents scripts/quality/mutation_equivalents.json

smoke: quality-runtime
	uv run osm-polygon-wikidata-only --help
	uv run osm-polygon-wikidata-only sync-dir --help

diff-review:
	git diff --check
	@test -z "$$(git diff --name-only --diff-filter=U)"
	@git status --short --branch

preprocessing-check: quality-runtime
	uv sync --frozen --directory preprocessing
	COVERAGE_FILE="$(QUALITY_REPORT_DIR)/preprocessing.coverage" uv run --directory preprocessing --frozen \
		python -m pytest -q -p no:cacheprovider --basetemp="$(TMPDIR)/preprocessing-pytest" \
		--cov=osm_polygon_wikidata_only_preprocessing --cov-branch --cov-fail-under=0 --cov-report=term-missing
	uv run python -m coverage json --data-file="$(QUALITY_REPORT_DIR)/preprocessing.coverage" \
		-o "$(QUALITY_REPORT_DIR)/preprocessing-coverage.json"
	uv run --frozen ty check --project preprocessing --python preprocessing/.venv preprocessing/src
	$(MAKE) preprocessing-package-smoke

preprocessing-package-smoke: quality-runtime
	@smoke_dir=$$(mktemp -d "$(TMPDIR)/preprocessing-package-smoke.XXXXXX") && \
		trap 'rm -rf "$$smoke_dir"' EXIT && \
		UV_OFFLINE=1 uv build --directory preprocessing --out-dir "$$smoke_dir/dist" && \
		UV_OFFLINE=1 uv venv --python "$$(uv run python -c 'import sys; print(sys.executable)')" "$$smoke_dir/venv" && \
		UV_OFFLINE=1 uv pip install --no-deps --python "$$smoke_dir/venv/bin/python" "$$smoke_dir/dist/"*.whl && \
		"$$smoke_dir/venv/bin/python" scripts/quality/package_smoke.py \
		--distribution osm-polygon-wikidata-only-preprocessing \
		--package osm_polygon_wikidata_only_preprocessing \
		--entry-point osm-polygon-wikidata-only-preprocessing

package-smoke: quality-runtime
	@smoke_dir=$$(mktemp -d "$(TMPDIR)/package-smoke.XXXXXX") && \
		trap 'rm -rf "$$smoke_dir"' EXIT && \
		UV_OFFLINE=1 uv build --out-dir "$$smoke_dir/dist" && \
		UV_OFFLINE=1 uv venv --python "$$(uv run python -c 'import sys; print(sys.executable)')" "$$smoke_dir/venv" && \
		UV_OFFLINE=1 uv pip install --no-deps --python "$$smoke_dir/venv/bin/python" "$$smoke_dir/dist/"*.whl && \
		"$$smoke_dir/venv/bin/python" scripts/quality/package_smoke.py \
		--distribution osm-polygon-wikidata-only \
		--package osm_polygon_wikidata_only \
		--resource hf/ne_110m_admin_0_countries.geojson \
		--resource assets/dataset_hero.png \
		--resource assets/dataset_hero_v2.png \
		--resource cli/grid5000.py \
		--resource cli/audit_containment.py \
		--entry-point osm-polygon-wikidata-only \
		--entry-point osm-polygon-wikidata-only-enforce-integrity \
		--entry-point osm-polygon-wikidata-only-audit-remote \
		--entry-point osm-polygon-wikidata-only-trackio \
		--entry-point osm-polygon-wikidata-and-wikipedia-trackio

build: quality-runtime
	uv build

docs: quality-runtime
	uv run python -m mkdocs build --strict --site-dir "$(QUALITY_REPORT_DIR)/site"
	uv run python scripts/assemble_docs_site.py --site-dir "$(QUALITY_REPORT_DIR)/site"

## No known vulnerability in either locked dependency set.
audit: quality-runtime
	# georeset-common is our own git-tagged package, not on PyPI: nothing to audit, and no hash to require.
	uv export --frozen --all-groups --all-extras --no-emit-project --no-emit-package georeset-common --quiet \
		-o "$(QUALITY_TMP_DIR)/audit-requirements.txt"
	uvx pip-audit==2.9.0 --strict --disable-pip --require-hashes -r "$(QUALITY_TMP_DIR)/audit-requirements.txt"
	uv export --frozen --directory preprocessing --all-groups --no-emit-project --quiet \
		-o "$(QUALITY_TMP_DIR)/audit-preprocessing-requirements.txt"
	uvx pip-audit==2.9.0 --strict --disable-pip --require-hashes \
		-r "$(QUALITY_TMP_DIR)/audit-preprocessing-requirements.txt"

## Time the hot pure functions and the workload benchmarks (benchmarks/ is not part of the normal test run).
bench:
	$(PYTEST) benchmarks --no-cov -q

bench-json:  ## The pytest-benchmark JSON that CI uploads and compares (OUT, default bench.json)
	$(PYTEST) benchmarks --no-cov -q --benchmark-json=$(or $(OUT),bench.json)

## Compare with benchmarks/baseline.json (recorded on the CI runner type). Fails on a >25 % median regression
## only when MODE=enforce.
bench-compare:
	uv run python scripts/quality/bench_compare.py --baseline benchmarks/baseline.json \
		--current $(or $(OUT),bench.json) --threshold 0.25 --mode $(or $(MODE),warn)

property-tests: quality-runtime
	$(PYTEST) -q --no-cov --basetemp="$(TMPDIR)/property-pytest" -n auto --dist loadfile tests/property

acceptance-tests: quality-runtime
	$(PYTEST) -q --no-cov --basetemp="$(TMPDIR)/acceptance-pytest" -n auto --dist loadfile tests/acceptance \
		tests/pipeline/test_end_to_end.py tests/pipeline/test_sync_recovery_integration.py

SKELETONS := src/osm_polygon_wikidata_only/hf/card_skeletons

card:  ## Both Hub cards' promises about their files, and their frozen structure ($(SKELETONS)); nightly in Card
	uv run python -m georeset_common.card_check NoeFlandre/osm-polygon-wikidata-only \
		--skeleton $(SKELETONS)/osm-polygon-wikidata-only.skeleton
	uv run python -m georeset_common.card_check NoeFlandre/osm-polygon-wikidata-and-wikipedia \
		--skeleton $(SKELETONS)/osm-polygon-wikidata-and-wikipedia.skeleton

release-stats-dry-run: quality-runtime  ## Recompute and validate both cards and reports of DATA_ROOT, no upload
	uv run osm-polygon-wikidata-only release-stats --data-root "$(DATA_ROOT)" \
		--confirm-repo NoeFlandre/osm-polygon-wikidata-only \
		--confirm-repo NoeFlandre/osm-polygon-wikidata-and-wikipedia

release-stats: quality-runtime  ## Recompute, publish and verify both cards and reports of DATA_ROOT
	uv run osm-polygon-wikidata-only release-stats --data-root "$(DATA_ROOT)" \
		--confirm-repo NoeFlandre/osm-polygon-wikidata-only \
		--confirm-repo NoeFlandre/osm-polygon-wikidata-and-wikipedia \
		--apply

trackio: quality-runtime
	uv run osm-polygon-wikidata-only-trackio

## The minimal non-root runtime image; this never touches a data root.
docker-build:
	docker build --target runtime --tag osm-polygon-wikidata-only:local .

docker-help: docker-build
	docker run --rm osm-polygon-wikidata-only:local --help

## The development image runs the test suite; it uses no production data.
docker-test:
	docker build --target development --tag osm-polygon-wikidata-only:dev .
	docker run --rm osm-polygon-wikidata-only:dev

## The development lint, type and test checks inside the image; this uses no production data.
docker-check:
	docker build --target development --tag osm-polygon-wikidata-only:dev .
	docker run --rm osm-polygon-wikidata-only:dev bash -lc \
		'task_dir=/tmp/osm-polygon-wikidata-only-docker-check && \
		mkdir -p "$$task_dir/tmp" "$$task_dir/uv-cache" && \
		export TMPDIR="$$task_dir/tmp" UV_CACHE_DIR="$$task_dir/uv-cache" && \
		uv run pytest -q && \
		uv run ruff check . && \
		uv run ruff format --check . && \
		uv run ty check --error-on-warning src tests scripts'

## Opt-in data and publish run for a host DATA_ROOT holding `raw/` and the resumable state.
docker-run: docker-build
	docker run --rm -it \
		--user "$$(id -u):$$(id -g)" \
		--env HOME=/app/.quality-runtime/home \
		--mount "type=bind,src=$(DATA_ROOT),dst=/data" \
		--mount "type=bind,src=$(DATA_ROOT)/raw,dst=/data/raw,readonly" \
		--env HF_TOKEN \
		--env WIKIMEDIA_BOT_USERNAME \
		--env WIKIMEDIA_BOT_PASSWORD \
		--env WIKIMEDIA_REQUESTS_PER_MINUTE \
		osm-polygon-wikidata-only:local \
		sync-dir /data/raw --data-root /data --skip-existing --push
