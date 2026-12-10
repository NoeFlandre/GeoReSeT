#!/usr/bin/env bash
# CPU job: plan every unit of the release (GlotLID on website sentences, routing, deduplication); with
# PR=<n>, only the untranslated rows of that pull request of the dataset; with STAGING=<n>, those of the
# pull request repair_assemble_job.sh will open from that staging pull request, before it is open (a node
# with 160 GB of RAM, as for repair_assemble_job.sh).
#   oarsub -n georeset-plan -p "gpu_count=0" -l nodes=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "bash <code>/scripts/g5k/plan_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
georeset translate-plan --scratch "$WORK/scratch" --workers "${WORKERS:-$(( $(nproc) / 4 ))}" ${UNITS:+$(printf -- '--unit %s ' $UNITS)} ${PR:+--pr "$PR"} ${STAGING:+--staging "$STAGING"}
