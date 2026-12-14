#!/usr/bin/env bash
# CPU job: rewrite one vector folder (FOLDER: embeddings or embeddings_en) in row groups the Hub viewer can
# read, into the open Hub pull request PR. The node needs about twice the folder's size free in /tmp.
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${FOLDER:?set FOLDER to the vector folder to regroup}"
: "${PR:?set PR to the open Hub pull request to commit to}"
df -h /tmp | tail -1
georeset regroup --folder "$FOLDER" --pr "$PR" --work "$WORK/regroup"
