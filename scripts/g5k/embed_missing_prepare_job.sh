#!/usr/bin/env bash
# CPU job, once per site: download the embedding model into the site's queue folder, for the workers.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
georeset embed-missing-model --dest "$Q/model"
