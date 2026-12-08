# Sourced by the embedding jobs: env.sh (the image, the node-local work folder), plus the site's queue.
# The model is fetched once per site into $Q/model (embed_missing_prepare_job.sh); the Hub is written only
# by the controller.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
Q="${SITE_Q:-$HOME/georeset-embed}"  # a site whose home is full keeps its queue and model in /tmp
QUEUE="$Q/queue"
trap 'rm -rf "$WORK" "/dev/shm/georeset-model-${OAR_JOB_ID:-$$}"' EXIT
