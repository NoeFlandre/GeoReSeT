#!/usr/bin/env bash
# GPU job: force the benchmark's cut LFM2.5 answers and print how they score (georeset repair-benchmark).
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
georeset repair-benchmark --scratch "$WORK/scratch"
