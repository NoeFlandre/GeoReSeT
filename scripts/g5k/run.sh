#!/usr/bin/env bash
# OAR job running one georeset-assess command from the image, for example:
#   oarsub -q abaca -l gpu=1,walltime=0:30 -n gr-knn \
#     -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
#     "bash gr-eval/code/scripts/g5k/run.sh knn"
# The command gets --root gr-eval appended.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
W="/tmp/gr-run-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
# Downloads stay on the node, never in the 25 GB home.
export HF_HOME="$W/hf" HF_XET_HIGH_PERFORMANCE=1
georeset-assess "$@" --root "$ROOT"
