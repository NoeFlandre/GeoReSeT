# The same targets as every GeoReSeT repository: `make check` runs everything CI runs on a pull request.
# GeoReSeT-common needs Python 3.13 and this project runs on 3.12, so its tools run in their own environment
# through uvx, at the tag below.
MUTATION_CHILDREN ?= 4
BASE ?= origin/main
DOCKER_IMAGE := osm-polygon-website-tag:local

.PHONY: sync format check lint lock shared spelling workflows shell dead-code duplicates deps type test crap \
	audit build docs focused bench bench-save bench-compare mutate mutation-clean mutation-scope mutation-module \
	mutation-gate card release-stats-dry-run release-stats release-verify docker-build docker-smoke

sync:
	uv sync --locked

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap audit build docs  ## Everything CI runs on a pull request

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
	uv run pytest -n auto --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json

crap: test  ## CRAP < 6 for every function
	uv run python -m georeset_common.crap coverage.json 6

audit:  ## No locked dependency with a known vulnerability (PyPI advisory database)
	uv export --locked --no-hashes --no-emit-project --quiet > /tmp/osm-polygon-website-tag-requirements.txt
	uvx pip-audit==2.10.1 --requirement /tmp/osm-polygon-website-tag-requirements.txt --disable-pip --no-deps

build:
	uv build

docs:
	uv run mkdocs build --strict

focused:  ## Seconds, not minutes: only the tests the diff against BASE can break
	@targets="$$(uv run python scripts/quality/select_tests.py --base "$(BASE)")"; \
	if [ -z "$$targets" ]; then echo 'No testable change; nothing to run.'; \
	elif [ "$$targets" = BROAD ]; then uv run pytest tests/architecture tests/quality -q; \
	else uv run pytest $$targets -q; fi

bench:  ## The opt-in performance suite
	uv run pytest -m benchmark tests/benchmarks --no-cov -p no:cacheprovider -q

bench-save:  ## Save a baseline named NAME (default base)
	uv run pytest -m "benchmark or benchmark_stress" tests/benchmarks --no-cov -p no:cacheprovider -q \
		--benchmark-save=$(or $(NAME),base)

bench-compare:  ## Fail if a median is more than 25% slower than the saved baseline
	OSM_POLY_BENCHMARK_ACCEPTANCE=1 uv run pytest -m "benchmark or benchmark_stress" tests/benchmarks --no-cov \
		-p no:cacheprovider -q --benchmark-compare --benchmark-compare-fail=median:25% \
		--benchmark-json=/tmp/osm-polygon-website-tag-benchmarks.json

# Mutation testing. A full sweep is about fourteen thousand mutants, hours of work: the Mutation sweep workflow
# runs it every night per package area, and pull requests run the shards of the functions they change.
mutate: mutation-clean  ## The full sweep, then the gate against docs/quality/mutation-baseline.txt
	HYPOTHESIS_PROFILE=mutation uv run python scripts/quality/mutation_runner.py run --max-children $(MUTATION_CHILDREN)
	$(MAKE) mutation-gate

mutation-clean:  ## A run starts from a clean workspace, or the gate reads verdicts it never checked
	uv run python -c "import pathlib, shutil; \
	[shutil.rmtree(p, ignore_errors=True) for p in ('mutants', '.pytest_cache')]; \
	[shutil.rmtree(p) for d in ('src', 'tests', 'scripts') for p in pathlib.Path(d).rglob('__pycache__')]"

mutation-scope:  ## The mutmut filters of the functions changed against BASE
	uv run python scripts/quality/mutation_scope.py --base "$(BASE)"

mutation-module: mutation-clean  ## One shard: FILTERS is its space-separated list of mutmut filters
	@HYPOTHESIS_PROFILE=mutation uv run python scripts/quality/mutation_runner.py run \
		--max-children $(MUTATION_CHILDREN) $(FILTERS); status=$$?; \
	if [ $$status -eq 86 ]; then echo 'Mutation gate passed: the shard contains no mutants.'; exit 0; fi; \
	if [ $$status -ne 0 ]; then exit $$status; fi; \
	$(MAKE) mutation-gate SCOPES="$(foreach f,$(FILTERS),--scope $(f))"

mutation-gate:  ## Fail on any unverified mutant the baseline does not record (SCOPES limits it to a shard)
	uv run mutmut results --all true > /tmp/osm-polygon-website-tag-mutmut-results.txt
	uv run python scripts/quality/mutation_gate.py --results /tmp/osm-polygon-website-tag-mutmut-results.txt \
		--baseline docs/quality/mutation-baseline.txt --strict-baseline $(SCOPES)

card:  ## The Hub card's promises about its files, and its frozen structure; the Card workflow runs it nightly
	uv run python -m georeset_common.card_check NoeFlandre/osm-polygon-website-tag \
		--skeleton src/osm_polygon_website_tag/publishing/card.skeleton

release-stats-dry-run:  ## Verify and recompute the card and statistics of RUN_DIR without uploading
	uv run osm-polygon-website-tag release-stats --run-dir "$(RUN_DIR)" \
		--confirm-repo 'NoeFlandre/osm-polygon-website-tag'

release-stats:  ## Recompute, publish and verify only the card and statistics of RUN_DIR
	uv run osm-polygon-website-tag release-stats --run-dir "$(RUN_DIR)" \
		--confirm-repo 'NoeFlandre/osm-polygon-website-tag' --apply

release-verify:  ## The strict data-integrity gate for a real RUN_DIR: verify every shard, recompute the card
	uv run osm-polygon-website-tag verify-results --run-dir "$(RUN_DIR)"
	$(MAKE) release-stats-dry-run RUN_DIR="$(RUN_DIR)"

docker-build:
	docker build --pull --target runtime --tag "$(DOCKER_IMAGE)" .

docker-smoke: docker-build
	docker run --rm --read-only --tmpfs /tmp:rw,noexec,nosuid,size=128m "$(DOCKER_IMAGE)" --help
