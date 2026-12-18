#!/usr/bin/env bash
# GPU job: COMET-22 and MetricX-24 for the translation benchmark's new rows that have none yet.
# Usage: [MODEL=<model folder>] benchmark_metrics_job.sh
# The metrics run from ../translation_metrics.py in its own locked environment (uv, Python 3.12, in the job's
# scratch space): their libraries pin versions the package's image cannot share.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$WORK/uv" UV_PYTHON_INSTALL_DIR="$WORK/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$WORK/in" "$WORK/out"
pampa-corpus benchmark-fetch results "$WORK/in" ${MODEL:+--model "$MODEL"} > "$WORK/files"
while read -r shard; do
  out="$WORK/out/${shard#"$WORK/in/results/"}"
  mkdir -p "$(dirname "$out")"
  uv run --locked --script "$SRC/scripts/translation_metrics.py" "$shard" "$out"
  pampa-corpus benchmark-put "$WORK/out" scored
  rm -f "$shard" "$out"
done < "$WORK/files"
