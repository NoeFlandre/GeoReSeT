#!/usr/bin/env bash
# GPU job: one shard of the texts v4.0 adds, labelled in one round (pampa-corpus leftovers-shard). A shard already
# staged is skipped, so submitting a shard again is safe.
# Usage: ROUND=<gemma4|lfm25> PR=<staging pull request> INDEX=<shard> COUNT=<shards> leftovers_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus leftovers-shard --round "${ROUND:?}" --pr "${PR:?}" --index "${INDEX:?}" --count "${COUNT:?}" --scratch "$WORK/scratch"
