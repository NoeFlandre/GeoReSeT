# 0003. Dense platforms are capped at 1,000 photos per H3 cell, by a seeded hash

Status: Accepted (2026-12-08)

## Context

Mapillary and Wikimedia photos crowd into a few cities and roads. Left as they are, they would dominate any
model trained on the dataset, and storage and captioning costs would go to near-duplicate street views.

## Decision

- In each H3 cell at resolution 5 (about 250 km²), Mapillary and Wikimedia keep at most 1,000 photos (`cap.py`).
  The other platforms are not capped.
- Within a cell, the photos kept are those whose SHA-256 of a fixed seed, the platform and the photo id sorts
  first. The choice does not depend on row order and is the same on every run.
- `cap` only reports the photos to drop; `rewrite-cap` removes them from the shards, the index and the flags.
  Nothing records the dropped photos.

## Consequences

- The dataset is more even across places, and the cap is reproducible from the code alone.
- Dense places are under-represented compared with the platforms.
- Changing the cap or the seed means a new rewrite of the shards, not an edit in place.
