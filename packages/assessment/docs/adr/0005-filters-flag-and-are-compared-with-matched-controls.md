# 0005. Noise filters flag sentences and are compared with size- and mix-matched controls

Status: Retired (2026-12-13): the audit, its code and its files were removed ([#377](https://github.com/NoeFlandre/GeoReSeT/issues/377))

## Context

Dropping sentences changes two things at once: which sentences are scored, and how many and of what kind.
A filter that removes hard sources or rare classes raises F1 without removing any noise, and two filters that
remove different amounts cannot be compared on their raw scores. A new LLM run per filter would also mix in a
different sample and hours of GPU time.

## Decision

- A filter is a yes/no flag per sentence (`filters.corpus_flags`). Nothing is removed from the corpus, and the
  audit reports without choosing a filter.
- Every arm is a subset of the same scored sample. A filter is compared with controls that drop as many
  sentences at random, and in the same number per source and level-1 gold classes (*matched*).
- The reported effect is the filter minus the mean of its matched controls, with a paired bootstrap interval
  and a Holm-corrected p-value. The primary number is the level-1 macro F1 effect.
- The nearest neighbours are also searched again without each filter's sentences, on test sentences and test
  places fixed across arms.

## Consequences

- Filters compare with each other through their effects, whatever share they remove.
- The audit runs in about an hour on a CPU, plus one GPU job per pool for the search.
- A fresh LLM sample without a filter's sentences is not part of it; it would confirm a filter at full size.
