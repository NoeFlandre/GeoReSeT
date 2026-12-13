#!/usr/bin/env bash
# shellcheck disable=SC2034  # BASE and ROOT are read by the scripts that source this file
# Shared settings of the Grid'5000 scripts. Sourced, never run.
# Every site has its own home: ~/gr-eval holds the code (a git checkout, see deploy.sh), the order, the queue
# and the model, so jobs copy from their own site's NFS only. Job logs go to ~/georeset-logs/GeoReSeT-Corpus-Assessment.

source "$(dirname "${BASH_SOURCE[0]}")/sites.sh"
# The shared root: its code and model serve every other root of the site (prepare.sh links them).
BASE="$HOME/gr-eval"
# The pool root under the home folder: gr-eval by default, another one with GR_ROOT.
ROOT="$HOME/${GR_ROOT:-gr-eval}"
# The code these scripts belong to: a root's `code` link picks the code it runs.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# start_image: pull the image CI built for CODE's commit (image.sh), for the commands below, and export the
# Hub token (HF_TOKEN, else the file HF_TOKEN_PATH, default ~/.hf_token). Jobs only.
start_image() {
  IMAGE_REPO=cr.hf.co/noeflandre/georeset-corpus-assessment IMAGE_PATHS=". ../common"  # the image of the last commit that touched this package or common
  # shellcheck source=image.sh
  source "$CODE/scripts/g5k/image.sh"
  HF_TOKEN="$(hub_token)"
  export HF_TOKEN
}

# Run the package from the image.
georeset-assess() {
  in_image georeset-assess "$@"
}
