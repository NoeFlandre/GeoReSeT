# GeoReSeT-common

The code and tooling that the GeoReSeT repositories share, written once and pinned by tag in each of
[GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus),
[GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) and
[GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos).

- **Runtime**, stdlib only, so the jobs' images gain no dependency: `retry` (the Hub retry policy),
  `abaca` (the [Grid'5000 helper](abaca.md)) and `sync` (the shared non-Python files).
- **Development checks**, with the `[tools]` extra: `crap`, `mutation` and `card_check`.

The [reference](reference.md) documents every function from its docstring.
