#!/usr/bin/env bash
# CPU job: build the explorer Space's data from a corpus release (cells, sample, FAISS index, manifest), then
# publish it and the app in space/. Everything stays in node-local /tmp (~100 GB for the release), nothing in $HOME.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "scripts/g5k/explorer_job.sh v2.3"
# The release is a tag or a commit. Further arguments go to explorer-publish: `--pr` sends the data as a pull request
# on the dataset (and not the app, which follows once it is merged).
set -euo pipefail
source "$(dirname "$0")/env.sh"
RELEASE="${1:-v2.3}"
df -h /tmp | tail -1
georeset explorer-build --release "$RELEASE" \
    --scratch "$WORK/release" --out "$WORK/out"
ls -la "$WORK/out"
georeset explorer-publish --data "$WORK/out" --app "$SRC/space" "${@:2}"
