#!/usr/bin/env bash
# CPU job: rewrite one folder of the dataset (FOLDER, e.g. labels/gemma4/raw) as train-NNNNN-of-MMMMM files of
# about TARGET_MB (default 500) in row groups of about GROUP_MB uncompressed (default 64), into the open Hub
# pull request PR. The node needs about twice the folder's size free in /tmp.
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${FOLDER:?set FOLDER to the dataset folder to reshard}"
: "${PR:?set PR to the open Hub pull request to commit to}"
df -h /tmp | tail -1
pampa-corpus reshard --folder "$FOLDER" --pr "$PR" --target-mb "${TARGET_MB:-500}" --group-mb "${GROUP_MB:-64}" \
  --work "$WORK/reshard"
