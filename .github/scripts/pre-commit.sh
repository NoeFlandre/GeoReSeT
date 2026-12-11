#!/usr/bin/env bash
# pre-commit.sh FILE...: format, lint and type-check every package that FILE... touches (changed-packages.sh),
# as `make format` and `make type` do in the package.
set -euo pipefail
for package in $(bash "$(dirname "$0")/changed-packages.sh" "$@" | jq -r '.[]'); do
  (cd "packages/$package" && make format && uv run typos --force-exclude && make type)
done
