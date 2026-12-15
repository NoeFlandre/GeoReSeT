#!/usr/bin/env bash
# GPU job, once every repair shard is staged: label again what no shard decided, one shard of it
# (pampa-corpus repair-residual). A shard already staged is skipped. Submit it with repair_submit.sh, JOB=repair_residual.
# Usage: ROUND=<gemma4|lfm25> PR=<staging pull request> INDEX=<shard> COUNT=<shards> repair_residual_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus repair-residual --pr "${PR:?}" --round "${ROUND:?}" --index "${INDEX:-0}" --count "${COUNT:-1}" \
  --scratch "$WORK/scratch"
