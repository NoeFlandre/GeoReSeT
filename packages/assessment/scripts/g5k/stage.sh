#!/usr/bin/env bash
# stage_root DIR: copy what a nearest-neighbour job needs from ROOT into node-local DIR: the sample (order),
# the legend and the run record. Every nearest-neighbour method tests and trains on the sample alone.
# Sourced, never run.
stage_root() {
  mkdir -p "$1"
  cp "$ROOT/order.parquet" "$ROOT/legend.parquet" "$ROOT/variant.json" "$1/"
}
