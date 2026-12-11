#!/usr/bin/env bash
# OAR GPU job: experiments 2 and 3 (nearest neighbours) of one root, in node-local
# storage, for pools and vectors too big for the 25 GB home. For example:
#   GR_ROOT=<root> POOL=lyon.grid5000.fr:<folder>/pool.parquet oarsub -q abaca \
#     -p "cluster='granite'" -l gpu=1,walltime=8:00 -n gr-knn \
#     -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err "bash <root>/code/scripts/g5k/knn.sh"
# POOL, when set, is where the neighbour pool lives (see stage.sh). The vectors come from one copy of the corpus folder,
# the missing ones are embedded here, and only knn/ and knn_places/ go back home.
# With arguments, the job runs that command on the root instead of the two experiments, and brings
# back its filters/ folder: the noise-filter search, for example
#   GR_ROOT=gr-eval oarsub ... "bash gr-eval/code/scripts/g5k/knn.sh ablate-knn --pool eunis/sentences/yes/lfm25"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
W="/tmp/gr-knn-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
export HF_HOME="$W/hf" HF_XET_HIGH_PERFORMANCE=1
source "$(dirname "${BASH_SOURCE[0]}")/stage.sh"
R="$W/root"
stage_root "$R"
# The embedding model at the revision that embedded the corpus (embedding.MODEL_REVISION), on node-local storage.
embedder="$(in_image python -c 'from georeset_corpus_assessment import embedding as e; print(e.MODEL_ID, e.MODEL_REVISION)')"
read -r embed_id embed_rev <<< "$embedder"
in_image hf download "$embed_id" --revision "$embed_rev" --local-dir "$W/harrier" > /dev/null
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
