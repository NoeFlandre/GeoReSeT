#!/usr/bin/env bash
# OAR CPU job, on any site: label files of the corpus' polygons with ESA WorldCover 2021 and copy them to the
# home site's ~/gr-wc-corpus. PARTS names the files of polygons/shapes/ (space-separated), REVISION the corpus
# commit to read. GDAL's block cache is capped per process. The map is read over HTTP from ESA's public bucket, so the job is bound by the network:
# it runs two processes per core. Done files are skipped; the home site then runs publish-corpus-labels --labels worldcover.
#   oarsub -q abaca -p gpu_count=0 -l nodes=1,walltime=4:00 -n gr-wc-corpus \
#     -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
#     "PARTS='polygons/shapes/train-00000-of-00015.parquet' REVISION=<sha> bash gr-eval/code/scripts/g5k/label_corpus_worldcover.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${PARTS:?set PARTS to files of polygons/shapes/}" "${REVISION:?set REVISION to the corpus commit}"
B="/tmp/gr-wc-corpus-$OAR_JOB_ID"
mkdir -p "$B/out"
trap 'rm -rf "$B"' EXIT
export HF_HOME="$B/hf" GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif \
  GDAL_HTTP_MAX_RETRY=8 GDAL_HTTP_RETRY_DELAY=5 VSI_CACHE=TRUE GDAL_CACHEMAX=256
start_image
ssh -o ConnectTimeout=20 "$HOME_SITE.grid5000.fr" mkdir -p gr-wc-corpus
for part in $PARTS; do
  georeset-assess label-corpus-worldcover --part "$part" --revision "$REVISION" --out "$B/out" \
    --workers "$((2 * $(nproc)))"
  name="$(basename "$part")"
  rsync -a -e "ssh -o ConnectTimeout=20" "$B/out/$name" "$HOME_SITE.grid5000.fr:gr-wc-corpus/"
  echo "copied $name"
done
echo "LABELLED $PARTS"
