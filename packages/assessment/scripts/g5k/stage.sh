#!/usr/bin/env bash
# stage_root DIR: copy what a nearest-neighbour job needs from ROOT into node-local DIR: the order, the
# legend, the run record and the neighbour pool. POOL, when set, is where the pool lives (rsync source); it
# defaults to the root's own pool.parquet when there is one, and without either the root's sample is the
# pool (as for the WorldCover runs). Sourced, never run.
stage_root() {
  mkdir -p "$1"
  cp "$ROOT/order.parquet" "$ROOT/legend.parquet" "$ROOT/variant.json" "$1/"
  if [ -z "${POOL:-}" ] && [ -f "$ROOT/pool.parquet" ]; then POOL="$ROOT/pool.parquet"; fi
  if [ -n "${POOL:-}" ]; then rsync -a "$POOL" "$1/pool.parquet"; fi
}
