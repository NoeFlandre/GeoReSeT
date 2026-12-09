#!/usr/bin/env bash
# GPU job, once every repair shard is staged: label again, in both rounds, what no shard decided
# (georeset repair-residual).
# Usage: PR=<staging pull request> ROUNDS="gemma4 [lfm25]" repair_residual_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rounds=()
for round in ${ROUNDS:?}; do rounds+=(--round "$round"); done
georeset repair-residual --pr "${PR:?}" "${rounds[@]}" --scratch "$WORK/scratch"
