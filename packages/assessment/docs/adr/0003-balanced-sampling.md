# 0003. The evaluation order is a seeded round-robin over H3 cells

Status: Accepted (2026-12-08)

## Context

The corpus is dense in a few places (European cities) and sparse elsewhere. A random sample would score the
model mostly on those places. The evaluation also grows in steps (1,000, then 10,000, then 100,000 texts), and
each step must stand on its own.

## Decision

- `sampling.round_robin` gives each text its H3 cell at resolution 5, then orders the pool in rounds: every
  round takes one text from each cell that still has texts. Within a cell and between cells, the order comes
  from a hash of the seed (42) and the id, so it does not depend on row order.
- The run keeps the first 100,000 positions. Every prefix is as balanced across cells as the pool allows.
- Scores are reported on the first 1,000, 10,000 and 100,000 positions, each with a 95% bootstrap interval.

## Consequences

- A small run is a valid preview of the large one, and the queue can stop at any item boundary.
- Sparse regions are over-represented compared with the corpus. Scores describe places, not sentences.
- The same seed and pool always give the same order, so runs on different models compare text by text.
