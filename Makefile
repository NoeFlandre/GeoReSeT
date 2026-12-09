# The GeoReSeT monorepo: each package under packages/ has its own Makefile, lock and checks. These targets run
# them all; CI runs only the packages a change touches (.github/scripts/changed-packages.sh).
PACKAGES := assessment common corpus photos

.PHONY: check workflows docs $(PACKAGES)

check: workflows $(PACKAGES)  ## Everything CI runs, for every package

$(PACKAGES):
	$(MAKE) -C packages/$@ check

workflows:  ## The CI scripts' tests, and the workflows: least privilege, no persisted credentials (zizmor)
	bash .github/scripts/test-changed-packages.sh
	cd packages/common && uv run zizmor --offline --quiet ../../.github/workflows

docs:  ## The documentation site: docs/index.html, and each package's docs under site/<package>/
	rm -rf site && mkdir site && cp docs/index.html site/
	set -e; for package in $(PACKAGES); do \
	  (cd packages/$$package && uv run mkdocs build --strict --site-dir ../../site/$$package); \
	done
