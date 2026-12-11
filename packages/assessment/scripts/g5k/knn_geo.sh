#!/usr/bin/env bash
# OAR CPU job: the location-only nearest neighbours of one root (`knn-geo`), in node-local storage,
# published to the Hub by the command itself: nothing comes back to the home but the logs. For example:
#   GR_ROOT=gr-eval oarsub -q abaca -p "gpu_count=0 AND memnode>=65536" -l nodes=1,walltime=1:00 \
#     -n gr-knn-geo -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
#     "bash gr-eval/code/scripts/g5k/knn_geo.sh --pool eunis/sentences/yes/lfm25"
# POOL, when set, is where the neighbour pool lives (see stage.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/stage.sh"
W="/tmp/gr-knn-geo-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
stage_root "$W/root"
georeset-assess knn-geo "$@" --root "$W/root"
