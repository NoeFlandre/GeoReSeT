#!/usr/bin/env bash
# CPU job: the English keys whose every translation is flagged, from the data files of $REVISION; then, when $PR
# is set, the embeddings_en files without them, committed to that dataset pull request.
set -euo pipefail
source "$(dirname "$0")/env.sh"
OUT="${DROP_OUT:-$HOME/georeset-drop/dropped.parquet}"
mkdir -p "$(dirname "$OUT")"
georeset translation-drop-keys --revision "${REVISION:?the release to read, e.g. v2.5}" --out "$OUT"
if [ -n "${PR:-}" ]; then
  georeset translation-drop-rewrite --pr "$PR" --keys "$OUT" --scratch "$WORK/drop"
fi
