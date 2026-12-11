#!/usr/bin/env bash
# Run on the laptop: check out BRANCH (default main) of the GitHub repository as ~/gr-eval/code on every site.
# Jobs run from the image CI built for that commit (image.sh), so the checkout only provides the job scripts
# and names the image; push the branch first, and wait for its image (merged to main, or "Run workflow").
# Usage: scripts/g5k/deploy.sh <g5k_login> [branch]
set -euo pipefail
LOGIN="${1:?usage: deploy.sh <g5k_login> [branch]}"
BRANCH="${2:-main}"
REPO_URL=https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment.git
source "$(dirname "$0")/sites.sh"

# A copy that is not a git checkout (the rsync of earlier versions) is replaced by a clone.
update="mkdir -p $REMOTE_DIRS && cd gr-eval \
  && { [ -d code/.git ] || { rm -rf code && git clone -q $REPO_URL code; }; } \
  && git -C code fetch -q origin $BRANCH && git -C code checkout -q --detach FETCH_HEAD \
  && git -C code log -1 --format=%h"
ssh -J "$LOGIN@access.grid5000.fr" "$LOGIN@$HOME_SITE.grid5000.fr" "
  for site in $SITES; do
    ssh -o ConnectTimeout=20 \$site.grid5000.fr '$update' | sed \"s/^/deployed to \$site at /\" \
      || echo \"NOT deployed to \$site\"
  done"
