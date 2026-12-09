#!/usr/bin/env bash
# Run on a Grid'5000 frontend: submit shards FIRST..LAST of one round of the label repair on this site, one GPU
# each, on GPUs with at least 40 GB (Gemma 4 E4B, or LFM2.5 with 4,096 tokens of reasoning in context).
# Usage: ROUND=<gemma4|lfm25> PR=<n> COUNT=<shards> repair_submit.sh FIRST LAST
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
logs="$HOME/georeset-logs/GeoReSeT-Corpus"
mkdir -p "$logs"
for index in $(seq "${1:?first}" "${2:?last}"); do
  oarsub -q abaca -n "repair-${ROUND:?}-$index" -p "gpu_mem >= 40000 AND cluster != 'grele'" -l gpu=1,walltime=6:00:00 \
    -O "$logs/%jobid%.out" -E "$logs/%jobid%.err" \
    "ROUND=$ROUND PR=${PR:?} INDEX=$index COUNT=${COUNT:?} bash $here/repair_job.sh"
done
