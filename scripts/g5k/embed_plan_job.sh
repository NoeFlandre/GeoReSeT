#!/usr/bin/env bash
# CPU job, once: upload the English texts to embed to the bucket as work shards.
set -euo pipefail
source "$(dirname "$0")/env.sh"
georeset embed-plan --scratch "$WORK/scratch"
