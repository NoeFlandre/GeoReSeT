#!/usr/bin/env bash
# CPU job (v5.0, issue #276): repack tables of the Corpus's sources/ into texts/ and add them to the staging
# pull request, one `georeset texts-repack` per table, one after another. A table whose check finds a lost,
# added or changed row stops the job before anything of it is uploaded. Nothing is deleted on the Hub.
# A node needs about 3x the largest table free in /tmp (wikipedia/sentences: 18 GB upstream, so about 60 GB).
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "PR=<n> TABLES='wikipedia/documents wikidata/facts' scripts/g5k/texts_repack_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
for table in ${TABLES:?}; do
  georeset texts-repack --table "$table" --pr "${PR:?}" --ref "${REF:-v4.0.2}" --work "$WORK/texts"
  rm -rf "$WORK/texts"
done
