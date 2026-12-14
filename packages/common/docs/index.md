# georeset-common

The code and tooling that the GeoReSeT packages share, written once and used, as a path dependency, by
[`packages/corpus`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/corpus),
[`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos).

- **Runtime**, stdlib only, so the jobs' images gain no dependency: `retry` (the Hub retry policy),
  `dispatch` (the [GPU dispatcher](dispatch.md); how the jobs run: [Grid'5000 jobs](abaca.md)), `sync`
  (the shared non-Python files), `stac` and `citation` (each dataset's STAC Collection and `CITATION.cff`),
  `front_matter` (each card's YAML header, block style) and `layout` (the shard file names and footer
  metadata of the [column vocabulary](vocabulary.md)).
- **Job tracking**, with the `[tracking]` extra: `tracking` logs a long job's progress and metrics to
  Trackio, in the shared Space `NoeFlandre/GeoReSeT-trackio`, when the job sets `GEORESET_TRACKIO`.
- **Development checks**, with the `[tools]` extra: `crap`, `mutation` and `card_check`.

The [reference](reference.md) documents every function from its docstring.
