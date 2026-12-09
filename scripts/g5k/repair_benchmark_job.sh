#!/usr/bin/env bash
# GPU job: score modes on the benchmark before any repair run (georeset repair-benchmark).
# Usage: MODES="gemma4 gemma4-thinking" [CUT_ONLY=1] repair_benchmark_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
modes=()
for mode in ${MODES:?}; do modes+=(--mode "$mode"); done
georeset repair-benchmark "${modes[@]}" ${CUT_ONLY:+--cut-only} --scratch "$WORK/scratch"
