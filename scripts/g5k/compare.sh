#!/usr/bin/env bash
# OAR CPU job on the home site, after both pools are finished and finalized:
# publishes the land-use pools (LFM yes and no, Gemma yes) and the comparison card in one Hub commit.
# Set GR_TAG (for example v1.0) to tag that commit.
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:30 -n gr-compare \
#     -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/compare.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
start_image
georeset-assess \
  publish-comparison --root "$HOME/gr-eval" --root "$HOME/gr-eval-no" --root "$HOME/gr-eval-gemma" \
  ${GR_TAG:+--tag "$GR_TAG"}
