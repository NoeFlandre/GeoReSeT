#!/usr/bin/env bash
# GPU job: one shard of the label repair (pampa-corpus repair-shard). A shard already staged is skipped, so
# submitting a shard again is safe.
# Usage: ROUND=<gemma4|lfm25> PR=<staging pull request> INDEX=<shard> COUNT=<shards> repair_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus repair-shard --round "${ROUND:?}" --pr "${PR:?}" --index "${INDEX:?}" --count "${COUNT:?}" --scratch "$WORK/scratch"
