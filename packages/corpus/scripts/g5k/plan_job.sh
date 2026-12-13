#!/usr/bin/env bash
# CPU job: plan every unit of the release (GlotLID on website sentences, routing, deduplication); with
# PR=<n>, only the untranslated rows of that pull request of the dataset.
#   oarsub -n georeset-plan -p "gpu_count=0" -l nodes=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "bash <code>/scripts/g5k/plan_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
# shellcheck disable=SC2086  # $UNITS is a space-separated list: one --unit per word
georeset translate-plan --scratch "$WORK/scratch" --workers "${WORKERS:-$(( $(nproc) / 4 ))}" ${UNITS:+$(printf -- '--unit %s ' $UNITS)} ${PR:+--pr "$PR"}
