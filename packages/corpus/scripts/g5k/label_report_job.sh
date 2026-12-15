#!/usr/bin/env bash
# CPU job: compare the labelling check's decisions with the dataset's labels; with LABEL_REMOVE=1, delete its bucket.
# Usage: LABEL_BUCKET=<owner>/<bucket> [LABEL_REMOVE=1] label_report_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus label-report \
  --bucket "${LABEL_BUCKET:?set LABEL_BUCKET}" --scratch "$WORK/scratch"
if [[ "${LABEL_REMOVE:-0}" == 1 ]]; then
  pampa-corpus label-remove --bucket "$LABEL_BUCKET"
fi
