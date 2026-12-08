#!/usr/bin/env bash
# Shared settings of the Grid'5000 scripts. Sourced, never run.
# Every site has its own home: ~/gr-eval holds the code (a git checkout, see deploy.sh), the order, the queue,
# the logs and the model, so jobs copy from their own site's NFS only.

source "$(dirname "${BASH_SOURCE[0]}")/sites.sh"
# The pool root under the home folder: gr-eval by default, another one with GR_ROOT.
ROOT="$HOME/${GR_ROOT:-gr-eval}"
# The code these scripts belong to: a root's `code` link picks the code it runs.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# start_image: pull the image CI built for CODE's commit (image.sh), for the commands below. Jobs only.
start_image() {
  IMAGE_REPO=cr.hf.co/noeflandre/georeset-corpus-assessment
  source "$CODE/scripts/g5k/image.sh"
}

# Run the package from the image.
georeset-assess() {
  in_image georeset-assess "$@"
}
