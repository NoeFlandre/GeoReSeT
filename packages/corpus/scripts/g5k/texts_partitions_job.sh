#!/usr/bin/env bash
# CPU job (v5.0, issue #276), after texts_repack_job.sh has staged wiki/links, wikipedia/documents and
# wikipedia/sections: check that sources/wiki/language_splits holds no row or column texts/ lacks, and stage
# the report (provenance/texts/language_splits.json). Exits 1 if it does. Nothing is deleted on the Hub.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=3:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "PR=<n> scripts/g5k/texts_partitions_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
georeset texts-partitions --pr "${PR:?}" --ref "${REF:-v4.0.2}" --work "$WORK/partitions"
