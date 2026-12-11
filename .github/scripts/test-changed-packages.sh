#!/usr/bin/env bash
# Tests of changed-packages.sh: run `bash .github/scripts/test-changed-packages.sh` (make check does).
set -euo pipefail
script="$(dirname "$0")/changed-packages.sh"
failures=0
expect() {
  local want="$1"; shift
  local got; got="$(bash "$script" "$@")"
  if [ "$got" != "$want" ]; then echo "FAIL changed-packages.sh $*: got $got, want $want"; failures=$((failures + 1)); fi
}
all='["assessment","common","corpus","photos"]'
expect '[]'
expect '["corpus"]' packages/corpus/src/georeset/cli.py
expect '["assessment","photos"]' packages/photos/README.md packages/assessment/Makefile packages/photos/x
expect "$all" packages/common/src/georeset_common/files/image.sh
expect "$all" packages/corpus/a packages/common/b
expect "$all" .github/workflows/ci.yml
expect "$all" Makefile packages/corpus/a
expect '[]' upstream/osm-polygon-website-tag/README.md
expect '["corpus"]' upstream/g5k-dispatch/x packages/corpus/a
[ "$failures" -eq 0 ] && echo "changed-packages.sh: all tests pass"
exit "$failures"
