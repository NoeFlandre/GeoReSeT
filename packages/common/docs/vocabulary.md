# Column vocabulary

The GeoReSeT datasets (Corpus, geotagged photos, Corpus Assessment) name the same things the same way, so tables
join without a mapping. A new table uses these names. An existing table that differs is renamed at its dataset's
next major release, and the renames are listed in the card's changelog.

| Concept | Column | Type | Not |
|---|---|---|---|
| Latitude, longitude (WGS 84, degrees) | `lat`, `lon` | float64 | `latitude`, `longitude` |
| Row identifier | `id` (Corpus sentence), `platform` + `photo_id` (photo) | string | |
| Where a row comes from | `source` (Corpus: `website`, `osm_description`, …), `platform` (photos: `flickr`, `mapillary`, …) | string | |
| Region | `region` (Geofabrik extract), `country` (ISO 3166-1 alpha-2), `continent` | string | |
| Language | `language` (ISO 639-3 + script, e.g. `fra_Latn`) | string | `lang`, `corpus_lang` |
| Licence of a row | `license` (SPDX id) | string | `licence` |
| An embedding | `vector` | list of float | `embedding` |
| Key of a text's embedding | `text_sha256` | string | |
| Model that made a value | `model` (Hub repo id), `model_revision` (commit) | string | `model_repo`, `llm`, `llm_revision` |
| Prompt of that model | `prompt_version`, `prompt_sha256` | string | |
| Code that made a value | `code_commit` | string | |
| Dataset a value was read from | `source_dataset`, `source_revision` | string | |

## Files

- Rows a dataset viewer reads: `<folder>/train-NNNNN-of-MMMMM.parquet`, the Hub's own shard naming.
- The photo tables are packed by photo shard (`shards-AAAAA-BBBBB.parquet`, with a `shard` column), because
  each row must point back to the image shard it comes from. That layout is documented on the photo card and is
  an exception, not a second convention.
- A folder that is not a viewer config (`sources/`, `benchmarks/`, `explorer/`) has its own `README.md`.

## Known differences, to rename at the next major release

| Dataset | Table | Today | Becomes |
|---|---|---|---|
| GeoReSeT-geotagged-photos | `caption_embeddings/`, `embeddings/` | `embedding` | `vector` |
| GeoReSeT-Corpus-Assessment | eval tables (`breakdown/`, `metrics`) | `llm`, `llm_revision` | `model`, `model_revision` |

Copies kept file for file as their upstream published them keep the upstream names: `sources/` and
`benchmarks/translation/` of the Corpus (`model_repo`, `corpus_lang`), and `sources/inaturalist/` of the photos
(`latitude`, `longitude`).
