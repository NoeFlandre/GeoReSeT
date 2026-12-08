#!/usr/bin/env bash
# OAR GPU job: experiments 2 and 3 (nearest neighbours) of one root, in node-local
# storage, for pools and vectors too big for the 25 GB home. For example:
#   GR_ROOT=<root> POOL=lyon.grid5000.fr:<folder>/pool.parquet oarsub -q abaca \
#     -p "cluster='granite'" -l gpu=1,walltime=8:00 -n gr-knn \
#     -O <root>/logs/%jobid%.out -E <root>/logs/%jobid%.err "bash <root>/code/scripts/g5k/knn.sh"
# POOL, when set, is where the neighbour pool lives (rsync source); it defaults to the
# root's own pool.parquet when there is one, and without either the root's sample is
# the pool (as for the WorldCover runs). The vectors come from one copy of the corpus folder,
# the missing ones are embedded here, and only knn/ and knn_places/ go back home.
# With arguments, the job runs that command on the root instead of the two experiments, and brings
# back its filters/ folder: the noise-filter search, for example
#   GR_ROOT=gr-eval oarsub ... "bash gr-eval/code/scripts/g5k/knn.sh ablate-knn --pool eunis/sentences/yes/lfm"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
W="/tmp/gr-knn-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
export HF_HOME="$W/hf" HF_XET_HIGH_PERFORMANCE=1
R="$W/root"
mkdir -p "$R" "$W/harrier"
cp "$ROOT/order.parquet" "$ROOT/legend.parquet" "$ROOT/variant.json" "$R/"
if [ -z "${POOL:-}" ] && [ -f "$ROOT/pool.parquet" ]; then POOL="$ROOT/pool.parquet"; fi
if [ -n "${POOL:-}" ]; then rsync -a "$POOL" "$R/pool.parquet"; fi
rsync -a "$BASE/harrier/" "$W/harrier/"
run() { georeset-assess "$@" --root "$R"; }
run knn-vectors
rm -rf "$HF_HOME"
run knn-embed --model-dir "$W/harrier"
if [ $# -gt 0 ]; then
  run "$@"
  cp -r "$R/filters" "$ROOT/"
else
  run knn
  run knn-places
  cp -r "$R/knn" "$R/knn_places" "$R/embedded.json" "$ROOT/"
fi
