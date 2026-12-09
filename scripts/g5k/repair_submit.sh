#!/usr/bin/env bash
# Run on a Grid'5000 frontend: submit shards FIRST..LAST of one round of the label repair on this site, one GPU
# each, on GPUs with at least 40 GB (Gemma 4 E4B, or LFM2.5 with 4,096 tokens of reasoning in context).
# JOB=leftovers submits the shards of the texts v4.0 adds instead (leftovers_job.sh), JOB=repair_residual the
# shards of what no shard decided (repair_residual_job.sh).
# Usage: ROUND=<gemma4|lfm25> PR=<n> COUNT=<shards> [JOB=leftovers|repair_residual] repair_submit.sh FIRST LAST
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
logs="$HOME/georeset-logs/GeoReSeT-Corpus"
mkdir -p "$logs"
for index in $(seq "${1:?first}" "${2:?last}"); do
  job="${JOB:-repair}"
  oarsub -q abaca -n "$job-${ROUND:?}-$index" -p "gpu_mem >= 40000 AND cluster != 'grele'" -l gpu=1,walltime=6:00:00 \
    -O "$logs/%jobid%.out" -E "$logs/%jobid%.err" \
    "ROUND=$ROUND PR=${PR:?} INDEX=$index COUNT=${COUNT:?} bash $here/${job}_job.sh"
done
