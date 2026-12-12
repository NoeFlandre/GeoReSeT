---
license:
- odbl
- cc-by-sa-4.0
- other
- cc0-1.0
- cc-by-2.0
- cc-by-4.0
pretty_name: GeoReSeT Corpus
language:
- fra
task_categories:
- text-classification
tags:
- openstreetmap
- land-use
- land-cover
- geospatial
- multilingual
size_categories:
- "n<1K"
configs:
- config_name: sentences
  data_files:
  - split: train
    path: "data/*/*/*.parquet"
  default: true
- config_name: labels_lfm25
  data_files:
  - split: train
    path: labels/lfm25/decisions.parquet
- config_name: shapes
  data_files:
  - split: train
    path: "polygons/shapes/*.parquet"
- config_name: embeddings
  data_files:
  - split: train
    path: "embeddings/*.parquet"
- config_name: eunis
  data_files:
  - split: train
    path: "polygons/eunis/*.parquet"
- config_name: embeddings_en
  data_files:
  - split: train
    path: "embeddings_en/*.parquet"
---

# GeoReSeT Corpus

How the corpus is made, from OpenStreetMap polygons to labelled sentences on the Hub:

![How the corpus is made: OpenStreetMap polygons link to websites, description tags and Wikipedia / Wikivoyage articles; their text is split into sentences in 1 languages; LFM2.5 and Gemma label each sentence for land-use relevance, NLLB translates it to English and Harrier embeds it; the corpus is published on the Hub, each sentence tied to its polygon](assets/pipeline.png)

*Figure: the pipeline, step by step; [Methodology](#methodology) gives the details of each step.*

**10 sentences in 1 languages, tied to 3 OpenStreetMap polygons (of 7 extracted) in 2 regions, each labelled for land-use / land-cover relevance by two LLMs.** English text comes with them: 7 sentences machine-translated with NLLB-200 and 3 already in English (see [English translations](#english-translations)).

[**Corpus Explorer**](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer): see where the sentences are, read them place by place, and find the ones closest to a description of a landscape, in any language. [**GeoReSeT Corpus Assessment**](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment): how well an LLM or a nearest-neighbour vote recovers the habitat and land cover of each place from these sentences.

Sentences come from the websites, `description` tags and Wikipedia / Wikivoyage articles linked to OpenStreetMap polygons. Every row is one sentence with its language and the location of the polygon it describes. Its relevance labels, one per LLM, are beside the rows in `labels/` (see [Labels](#labels)). Polygon shapes are in a separate `shapes` config.

**The full dataset**, all sentences:

![The full dataset per H3 cell](assets/map.png)

*Figure: sentences per [H3](https://h3geo.org) cell (about 1,770 km² each), on a log colour scale; Equal Earth projection.*

## Quick start

```python
from datasets import load_dataset

ds = load_dataset("me/data", split="train")  # every labelled sentence
# One language or one source: its folder of data/
fra = load_dataset("me/data", data_files="data/*/fra_Latn/*.parquet", split="train")
wiki = load_dataset("me/data", data_files="data/wikipedia/*/*.parquet", split="train")
# One region
afg = load_dataset(
    "me/data",
    data_files="data/wikipedia/*/*.parquet",
    split="train",
    filters=[("region", "==", "afghanistan")],
)
# LFM2.5's label of every sentence, joined on id
labels = load_dataset("me/data", "labels_lfm25", split="train")
```

Join the relevant sentences to their polygon shapes with DuckDB, reading only what the query needs:

```sql
SELECT s.text, p.osm_tag, p.geometry
FROM 'hf://datasets/me/data/data/wikipedia/*/*.parquet' s
JOIN 'hf://datasets/me/data/labels/lfm25/decisions.parquet' l USING (id)
JOIN 'hf://datasets/me/data/polygons/shapes/*.parquet' p ON p.polygon_id = s.polygon_ids[1]
WHERE s.region = 'afghanistan' AND l.decision = 'yes';
```

English only, whatever the original language:

```python
english = load_dataset("me/data", split="train").select_columns(["id", "text_en", "translation"])
```

## Sentences

<details>
<summary>Maps per source, and of the relevant sentences</summary>

**Sentences per source**: `website`, `osm_description`, then `wikipedia` and `wikivoyage` together:

![Website sentences per H3 cell](assets/map_website.png)
![OSM description sentences per H3 cell](assets/map_description.png)
![Wikipedia and Wikivoyage sentences per H3 cell](assets/map_wikimedia.png)

*Figure: sentences per H3 cell, top to bottom `website`, `osm_description`, then `wikipedia` and `wikivoyage`, each drawn over all sentences in grey; log colour scale.*

**Sentences LFM2.5 labelled relevant** (`decision` is `yes`):

![Sentences labelled relevant per H3 cell](assets/map_landuse.png)

*Figure: sentences LFM2.5 labelled relevant per H3 cell, drawn over all sentences in grey; log colour scale.*

</details>

Per source: how many sentences, words, polygons, languages and regions, and the share of sentences each model labelled relevant or left without an answer:

| Source | Sentences | Words | Polygons | Languages | Regions | Relevant (LFM2.5) | No answer (LFM2.5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% | 10.0% |
| **total** | 10 | 50 | 3 | 1 | 2 | 40.0% | 10.0% |

*Table: counts and label shares per source; shares are of the source's sentences.*

No answer: the share of sentences the model gave no usable yes/no for (`decision` = `failed`).

`polygons` counts distinct polygons linked to the sentences: 3 of the 7 polygons in `shapes` have at least one sentence. The others stay in `shapes` as the record of what was extracted; v4.1 adds a `has_text` column to mark them. Words are whitespace-separated tokens, so Chinese, Japanese and Thai are undercounted.

The 20 language labels with the most sentences, all sources together. A label is a language and its script (`srp_Cyrl`, `srp_Latn`), so one language can have several; the headline's 1 languages count each language once (see [Languages](#languages)).

![Sentences per language label (language + script), top 20](assets/languages.png)

*Figure: sentences per language label, the top 20 of 1.*

Sentences per continent: a sentence counts toward the continent of its first polygon's region (`continent`).

| Continent | Sentences | Linked polygons |
|---|---:|---:|
| europe | 10 | 3 |

*Table: sentences and the distinct polygons they link to, per continent, most sentences first.*

How much ground the text covers: the area of each polygon with text, the 3 that sentences link to, on an equal-area plane centred on the polygon. Half the polygons cover between 25 m² and 2.0 ha (median 500 m²); one in ten is under 10 m², one in ten over 3.0 km².

![Polygons per area, on a log scale of area](assets/areas.png)

*Figure: polygons with text per area, four bins per power of ten, from 1 m² to the largest; the dashed line is the median. Polygons overlap (a park in a city), so their areas are not summed.*

### Fields

Each row of `sentences` has these fields:

| Field | Type | Description |
|---|---|---|
| `id` | string | Stable id of the sentence (128-bit hex) |
| `text` | string | The sentence, byte-exact as labelled |
| `language` | string | ISO 639-3 + script (`fra_Latn`), see [Languages](#languages) |
| `source` | string | `website`, `osm_description`, `wikipedia` or `wikivoyage` |
| `polygon_ids` | list[string] | All polygons the sentence's document is linked to (`way/123`, `relation/45`) |
| `region` | string | Geofabrik extract of the first polygon (`afghanistan`, `us-texas`) |
| `continent` | string | Continent of that region |
| `lat`, `lon` | float | Centroid of the first polygon (WGS 84) |
| `name` | string | OSM `name` of the first polygon |
| `osm_tag` | string | Primary OSM tag of the first polygon (`landuse=forest`) |
| `area_m2` | float | Area of the first polygon, m² |
| `url` | string | Website, OSM object, or Wikipedia / Wikivoyage revision permalink |
| `license` | string | License of the text: `ODbL-1.0`, `CC-BY-SA-4.0` or `other` |
| `text_en` | string | The sentence in English: `text` itself when already English, else its NLLB translation; null when not translated (see [English translations](#english-translations)) |
| `translation` | string | Where `text_en` comes from: `original`, `nllb` or `unsupported` (language NLLB does not know) |
| `translation_language` | string | NLLB source code the sentence was translated from (`fra_Latn`, `zho_Hant`); null unless `translation = nllb` |
| `translation_flags` | list[string] | Failed checks on the translation (empty when none): `empty`, `repetition_loop`, `length_ratio_outlier`, `untranslated_copy`, `wrong_language`, `truncated`, `input_truncated` |

*Table: the fields of `sentences`, with their types.*

The `shapes` config holds one row per polygon: `polygon_id`, `osm_type`, `osm_id`, `name`, `osm_tag`, `region`, `continent`, `lat`, `lon`, `area_m2` and `geometry` (WKB, [GeoParquet](https://geoparquet.org) 1.1, WGS 84).

### Labels

Each labelling round has its folder in `labels/`, named by its model's alias (`lfm25` is [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B); see [Methodology](#methodology)), with one row per sentence of `data/` in `decisions.parquet`, loaded by the round's config, `labels_` and its model (`labels_lfm25`):

| Field | Type | Description |
|---|---|---|
| `id` | string | The sentence's `id` |
| `text_sha256` | string | SHA-256 (hex) of the sentence's `text` |
| `decision` | string | `yes`: the sentence describes land use, land cover or a geographic environment observable by remote sensing; `no`; or `failed`: no usable answer |
| `failure` | string | Why the answer was not usable (`unclosed_think`); null otherwise |
| `answer` | string | How the decision was reached: `reasoned` (after the model's reasoning or thinking) or `direct` (an answer given without it); null when `failed` |

*Table: the fields of each round's `decisions.parquet`.*

`raw/` holds each model's full output, with its reasoning, one row per distinct text, in the same layout for both rounds: `text_sha256`, `raw_output`, `finish_reason`, `truncated` (the output hit the token budget) and `generated_tokens`. For every text LFM2.5 failed on, it keeps the model's last output, cut off where it stopped. Each round's `agreement.json` checks its decisions against its raw outputs, `labels/agreement.json` compares the two rounds, and `labels/rounds.json` gives each round's model, settings, repair settings and GPU-hours.

### Languages

Labels follow GlotLID: ISO 639-3 + ISO 15924 script. How the language was found depends on the source:

* `website`: [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) on the whole page, so a sentence carries its page's label (an English menu line on a Hindi page is `hin_Deva`).
* `osm_description`: [Lingua](https://github.com/pemistahl/lingua-py), with GlotLID v3 as fallback.
* `wikipedia`, `wikivoyage`: the language edition of the article (`fr.wikipedia.org` → `fra_Latn`), not detected.

Why two detectors: descriptions are a few words long, and Lingua was chosen for its documented suitability on short text; GlotLID v3 only settles the ones Lingua leaves `uncertain`. Websites are whole pages, and GlotLID gives the card's label (ISO 639-3 + script) directly. Neither detector was benchmarked on this corpus (see the [description upstream's README](https://huggingface.co/datasets/me/data/blob/main/provenance/sources/description/README.md)).

The corpus covers **1 languages**: every language the [SaT](https://huggingface.co/segment-any-text/sat-3l-sm) sentence splitter supports,
with Chinese, Norwegian and Kurdish each split into its two languages (`cmn`/`yue`, `nob`/`nno`, `kmr`/`ckb`).
The `language` label also names the script, so a few languages have two labels (`srp_Cyrl`/`srp_Latn`, romanised `ben_Latn`…): 1 labels in all.
Text in other languages is handled by source: website pages are split by the same model, which needs no language code; descriptions are kept whole; each piece takes GlotLID's label, or its page's when GlotLID is unsure. Wikipedia and Wikivoyage paragraphs in other languages are left out.

## English translations

7 sentences were translated into English with [`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B) (6 distinct texts from 2 source languages, each translated once; 1 of them only in 3 `website` sentences that GlotLID v3 read as another language than their page's (see Source language below)); the others are English already or were left out:

| `translation` | Sentences |
|---:|---:|
| `nllb` | 7 |
| `original` | 3 |

*Table: sentences by `translation`, where their `text_en` comes from.*

The model was chosen on [`benchmarks/translation/`](https://huggingface.co/datasets/me/data/tree/main/benchmarks/translation), a benchmark of 17 open models on the corpus' languages into English, where NLLB-200 3.3B reaches chrF++ 66.4 and COMET-22 0.889; the settings below are the benchmark's.

* **Source language.** The row's `language`, except for `website` sentences, which carry their page's language: when GlotLID v3 gives a sentence another language with probability ≥ 0.9, that language is used (an English menu line on a Hindi page is kept as it is). Chinese (`cmn_Hani`) is read as Traditional (`zho_Hant`) when it has more Traditional-only than Simplified-only characters, else Simplified; `fas_Arab`, `ekk_Latn` and `yue_Hani` are NLLB's `pes_Arab`, `est_Latn` and `yue_Hant`; Serbian in Latin script is transliterated to Cyrillic first. Latin, Western Frisian, Uzbek in Cyrillic and romanized Indic and Arabic text are not supported (`unsupported`).
* **Decoding.** Greedy, float16, with [CTranslate2](https://github.com/OpenNMT/CTranslate2); each sentence alone (no document context); output budget 3× the source tokens, between 32 and 2,048 as in the benchmark, capped at 1,020 because CTranslate2 has no decoder position past 1,023 (outputs reaching the cap are flagged `truncated`).
* **Checks.** `translation_flags` lists the benchmark's failure checks (empty output, repeated n-grams, output length outside 0.33–3× the source's in words, a copy of the source, an output GlotLID v3 does not label English), plus `truncated` (the output budget was reached) and `input_truncated` (source over 1,022 tokens, cut):

| Check | Sentences | Share of translated |
|---|---:|---:|
| truncated | 1 | 14.3% |

*Table: translated sentences that failed each check, and their share of the translated sentences.*

## EUNIS labels

`polygons/eunis` gives each polygon the share of each [EUNIS](https://zenodo.org/records/16985100) habitat class over the pixels of the EUNIS wall-to-wall map whose centre lies inside it (`eunis_code`, `eunis_shares`, `max_eunis_share_code`, `max_eunis_share_label`), with the polygon's fields; join on `polygon_id`. If no pixel centre lies inside, the pixel under the polygon's centroid is used (`label_method` = `centroid`; otherwise `polygon`), with shares `[1.0]`. `unlabelled_reason` gives why a polygon has no label. Labels are null outside the map's coverage and on nodata pixels: 6 of the 7 polygons have one.


## Files

```
data/<source>/<language>/train-*.parquet   labelled sentences, sorted by region
labels/<model>/decisions.parquet           one label per sentence, by model (see [Labels](#labels))
labels/<model>/raw/train-*.parquet         the model's full outputs
polygons/shapes/train-*.parquet             polygon shapes (GeoParquet)
polygons/eunis/train-*.parquet             one row per polygon, with its EUNIS label and class shares (see [EUNIS labels](#eunis-labels))
embeddings_en/train-*.parquet              English translations of the relevant sentences, one vector each (see [Methodology](#methodology))
stac/collection.json                       the corpus's area and dates, as a STAC Collection
CITATION.cff                               how to cite this version of the dataset
benchmarks/relevance/                      the benchmark that chose the two labelling models: gold set, runs, predictions (README inside)
benchmarks/translation/                    the benchmark that chose the translation model (README inside)
texts/<source>/<table>/train-*.parquet     the fetched text the sentences come from: website pages, Wikipedia and Wikivoyage documents, sections and sentences, Wikidata facts, wiki links, OSM descriptions, and the first-round LFM2.5 labels (see [Methodology](#methodology))
provenance/sources/                        the upstream text datasets' cards, manifests and analyses, byte for byte, with files.csv listing every file sources/ held up to v4.0.2
explorer/                                  what the Corpus Explorer Space reads: map cells, a sample and its search index (README inside)
```

Configs, one per kind of table: `sentences` (default), `labels_lfm25`, `shapes`, `embeddings`, `eunis`, `embeddings_en`. Languages and sources are columns of `sentences`; read one with the `data_files` of its folder (see [Quick start](#quick-start)). `benchmarks/`, `texts/`, `provenance/` and `explorer/` are folders, not configs: read their files directly (each folder's README lists them).

The [STAC Collection](stac/collection.json) lets Earth-observation catalogues and tools such as pystac-client find the corpus by area and date. It is metadata only: the rows stay in the files above.

Every row of `data/` has the four translation columns (see [English translations](#english-translations)).

## Methodology

1. **Polygons.** Closed ways and multipolygon relations from the 386 regional [Geofabrik](https://download.geofabrik.de) extracts of OpenStreetMap, assembled with [osmium](https://osmcode.org/libosmium/). The extracts are kept on the Hub as [`osm-geofabrik-raw-pbf-extracts`](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts/tree/9424ac4df21cc9c14566d1f0ab3a92d17699cf33) (revision `9424ac4`). Since v5.0 the polygons, their places and the links to their text are taken from the extracts themselves by [`georeset extract` and `georeset rebuild`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/corpus): one `osmium export` per extract applies the three sources' selection rules, and every polygon's centroid and area come from one rule, an equal-area plane centred on its bounding box. [`provenance/sources/extracts.csv`](https://huggingface.co/datasets/me/data/blob/main/provenance/sources/extracts.csv) records, for each source and extract, the input file the upstream read and its SHA-256. One exception: 79 website pages (2,399 sentences) keep the 81 polygons they had in v4.0.2, mostly multipolygon relations that the website rule, which keeps closed ways only, does not select; [`provenance/v5/rebuild.json`](https://huggingface.co/datasets/me/data/blob/main/provenance/v5/rebuild.json) lists them under `carried`, and [#307](https://github.com/NoeFlandre/GeoReSeT/issues/307) tracks taking them from the extracts too.
2. **Text.** Three kinds of text attached to a polygon, fetched once by the upstream datasets and kept in [`texts/`](https://huggingface.co/datasets/me/data/tree/main/texts), one row per page or document with the `extracts` it was found in:
   * websites in `website` / `contact:website` tags, fetched and extracted with [Trafilatura](https://trafilatura.readthedocs.io): `texts/website/` ([code](https://huggingface.co/datasets/me/data/tree/main/provenance/code));
   * `description` and `description:*` tags: `texts/osm_description/` ([code](https://huggingface.co/datasets/me/data/tree/main/provenance/code));
   * Wikipedia and Wikivoyage articles reached through the `wikidata` tag, at a pinned revision: `texts/wikipedia/`, `texts/wikivoyage/`, with `texts/wikidata/facts/` and the polygon links in `texts/wiki/links/` ([code](https://huggingface.co/datasets/me/data/tree/main/provenance/code)).
3. **Language.** [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) for websites, [Lingua](https://github.com/pemistahl/lingua-py) with GlotLID fallback for descriptions, the language edition for Wikipedia and Wikivoyage (see [Languages](#languages)).
4. **Sentences.** Split with [SaT `sat-3l-sm`](https://huggingface.co/segment-any-text/sat-3l-sm); in languages it does not support, website pages are split all the same, descriptions are kept whole, and Wikipedia and Wikivoyage paragraphs are left out (see [Languages](#languages)).
5. **Labels.** Each sentence is classified twice, by two LLMs with the same prompt: does it describe land use, land cover or a geographic environment observable by remote sensing? Both models were chosen on [`benchmarks/relevance/`](https://huggingface.co/datasets/me/data/tree/main/benchmarks/relevance) (53 models, 25,500 labelled sentences in 85 languages), on [Grid'5000](https://www.grid5000.fr) GPUs. Each round's decisions (see [Labels](#labels)) and raw outputs, with reasoning, are in its folder; shares are of the 99,887,086 labelled sentences:

   | | [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) |
   |---|---|---|
   | Folder | `labels/lfm25/` | `labels/gemma4/` |
   | Code | [`filter-osm-datasets-llms-landuse`](https://huggingface.co/datasets/me/data/tree/main/provenance/code) (archived) | [`src/georeset/label/` @ `30271d9`](https://github.com/NoeFlandre/GeoReSeT/tree/30271d9356be0c1797a1ed10fa54f01037d49e3b/src/georeset/label) |
   | GPU-hours | about 3,100, from each job's first to last output | not recorded |
   | Per-source labels | `texts/<source>/labels/` | none: labelled on the corpus |
   | Decoding | Greedy, with reasoning, up to 4,096 tokens; SGLang with the [DSpark](https://huggingface.co/LiquidAI/LFM2.5-2.6B-DSpark) draft model | Sampled (temperature 1.0, top-p 0.95, top-k 64), with thinking, up to 4,096 tokens |
   | Benchmark macro F1 / balanced accuracy | 0.81 / 0.77 | 0.75 / 0.78 |
   | Relevant sentences | 31,777,817 (31.8%) | 36,187,145 (36.2%) |
   | No usable answer | 3,619,673 (3.6%), kept (see Repair below), including the 1,944,885 sentences v4.0 added or edited, which LFM2.5 did not label; Gemma's decision covers them | 181 after the repair |

   *Table: the two labelling rounds side by side; shares are of the 99,887,086 labelled sentences.*

   On the 96,267,323 sentences both models labelled, they agree on 84.3% (81,173,363).

   **Repair (v4.0).** Up to v3.5, some sentences had no usable answer. v4.0 repairs them under rules fixed before the runs ([ADR 0004](https://github.com/NoeFlandre/GeoReSeT/blob/cda86c56165917f47fc71f14ff384cd332d87fe5/docs/adr/0004-repair-failed-labels.md)), each checked on the 25,500-sentence benchmark first. Gemma's failed sentences were labelled again with thinking, which scored a balanced accuracy of 0.8006 against 0.7926 without it, with no unanswered or cut-off output. LFM2.5's were not: closing its cut-off reasoning and forcing an answer scored 0.44 on the benchmark items it had cut off, and a sampled retry 0.54, both below the bar of 0.70, so they stay `failed` in its round and Gemma's decision covers them.
6. **This dataset.** One row per sentence of each document (a document linked to several polygons appears once); overlapping extracts resolved to the most specific one; language codes normalized; sentences with fewer than two letters dropped, Wikipedia / Wikivoyage edit-link prefixes (`[ edit ]`) stripped, and rows made only of bracketed edit links or citations (`[ edit | edit source ]`, `[Smith 1998]`) removed. Join the raw outputs on `sha256(text)` = `text_sha256`. Code: https://github.com/me/code

7. **English translations.** NLLB-200 3.3B ([revision `1a07f7d`](https://huggingface.co/facebook/nllb-200-3.3B/tree/1a07f7d195896b2114afcb79b7b57ab512e7b43e)) through CTranslate2 on [Grid'5000](https://www.grid5000.fr) GPUs, with the settings of the [`benchmarks/translation/`](https://huggingface.co/datasets/me/data/tree/main/benchmarks/translation) benchmark ([code](https://huggingface.co/datasets/me/data/tree/main/provenance/code); see [English translations](#english-translations)). Code: https://github.com/me/code

8. **Embeddings of the English translations.** The 4 distinct `text_en` of the relevant sentences that NLLB-200 translated (`translation` = `nllb`) embedded like `embeddings`, in the same space: [`me/embedder`](https://huggingface.co/me/embedder) (sentence-transformers, bf16, or float32 on GPUs without bf16; instruction `Instruct: what\nQuery: `, last-token pooling, at most 512 tokens, L2-normalised), stored as float16 in `embeddings_en`, one row per distinct translation keyed by `text_en_sha256`, the SHA-256 (hex) of `text_en`; hash `text_en` to join them to the sentences. Relevant sentences already in English (`translation` = `original`) have theirs in `embeddings`. On [Grid'5000](https://www.grid5000.fr) GPUs. Code: https://github.com/me/code
## Considerations for using the data

* **Personal information.** Website text and descriptions may name people or give contact details, as published by the site owners or OpenStreetMap contributors; nothing is removed. Do not use the corpus to profile individuals.
* **Uneven coverage.** Text follows where OpenStreetMap is mapped and where websites and Wikipedia articles exist, so some regions and languages hold far more sentences than others.
* **Linked, not grounded.** A sentence is linked to a polygon by an OpenStreetMap tag, not by what it says; many sentences speak of something other than the place's land.
* **Labels are model outputs.** The two labelling models disagree on about one sentence in six (see [Methodology](#methodology)); treat the labels as noisy.

## License

* OpenStreetMap data (`osm_description` text, polygons, names, tags): [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), © OpenStreetMap contributors.
* Wikipedia and Wikivoyage text: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); `url` points to the exact revision for attribution.
* Website text (`license = other`): © the respective site owners, included for research. To have content removed, open a discussion on this repository.
* `text_en` of a `nllb` row is a machine translation of `text` and keeps `text`'s license. NLLB-200's weights are CC-BY-NC 4.0; the translations were produced for research.
* EUNIS labels (`polygons/eunis`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), derived from the [EUNIS habitat maps](https://zenodo.org/records/16985100) of Si-moussi et al. (2025).
* Wikidata facts (`texts/wikidata/`): [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The rest of `texts/` keeps the terms above: OpenStreetMap data ODbL, Wikipedia and Wikivoyage text CC BY-SA 4.0, website text the rights of each site.
* `benchmarks/relevance/` holds corpus sentences, under the terms above. `benchmarks/translation/` adds benchmark text under its own licences, FLORES+ ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), Tatoeba ([CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)), NTREX and WMT (per their dataset cards), and the models' outputs.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/GeoReSeT/releases). From v5.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the latest GeoReSeT release when they were written:

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v5.0 | 2026-12-12 | Built straight from the Geofabrik extracts ([#276](https://github.com/NoeFlandre/GeoReSeT/issues/276)): polygons, their places and their links to text come from the extracts by `georeset rebuild` (3,499,951 polygons, was 3,704,364; 2,603,270 with text), every sentence kept with its text and labels unchanged; Wikipedia and Wikivoyage polygon ids are OpenStreetMap ids, no longer osmium area ids; `sources/` replaced by `texts/` (the fetched text, one row per page or document, nothing lost) and `provenance/sources/` (the upstream cards, manifests and analyses, byte for byte), `sources/` stays readable at v4.0.2; polygon areas shown as a figure | [`corpus-v5.0`](https://github.com/NoeFlandre/GeoReSeT/releases/tag/corpus-v5.0) |
| v4.0.2 | 2026-12-11 | `sources/extracts.csv` added: one record per source and Geofabrik extract, the same columns for the three sources, each naming its input extract by SHA-256 and saying how the source's own record ties to it ([#266](https://github.com/NoeFlandre/GeoReSeT/issues/266)) | v2.0.0 |
| v4.0.1 | 2026-12-11 | `wrong_language` in `translation_flags` checked again with GlotLID v3, the model of the corpus's languages, for every NLLB translation: v4.0's new and edited rows had been checked with GlotLID v4, which replaced v3 as the model's default file on 2026-12-10 ([#248](https://github.com/NoeFlandre/GeoReSeT/issues/248)); card: `sources/` links to the GeoReSeT repo, EUNIS licence | v2.0.0 |
| v4.0 | 2026-12-11 | Every sentence has a decision from both rounds: Gemma's failed sentences labelled again, LFM2.5's kept as `failed` (see [Methodology](#methodology)); an `answer` column and one `raw/` layout for both rounds, with agreement files; the texts v3.0 left unsplit labelled and moved into `data/`, so their separate config is gone; edit-link prefixes stripped; new and edited sentences translated and embedded | v2.0.0 |
| v3.5 | 2026-12-09 | Code links point to the git bundles in `provenance/code/` instead of the source repos, which are now private | v2.0.0 |
| v3.4 | 2026-12-09 | `benchmarks/relevance/`, `benchmarks/translation/` and `sources/` added: the relevance benchmark and its gold set, the translation benchmark and the three upstream text datasets, folded in from their own datasets, with nothing lost | v2.0.0 |
| v3.3 | 2026-12-09 | WorldCover labels of every polygon, `polygons/worldcover` (config `worldcover`), in the layout of the EUNIS ones; the EUNIS line of Files aligned | v2.0.0 |
| v3.2 | 2026-12-09 | Every table and figure introduced by a sentence and captioned; the embedding step says which texts it counts; where the translations' extra source languages come from | v2.0.0 |
| v3.1 | 2026-12-09 | Both models' no-answer shares side by side; the language chart titled, captioned and counted by label; the continent table introduced; languages counted by ISO code, not script; why GlotLID and Lingua | v2.0.0 |
| v3.0 | 2026-12-09 | One config per kind of table: `all` renamed `sentences`, the source and language configs removed (load their `data/` folder with `data_files`), `labels_lfm25` and `labels_gemma4` added; no file moved. Pin `revision="v2.7"` for the old names | v2.0.0 |
| v2.7 | 2026-12-09 | A STAC Collection of the corpus's area and dates, `stac/collection.json` | v2.0.0 |
| v2.6 | 2026-12-05 | The shapes config named `shapes`, as its folder | v2.0.0 |
| v2.5 | 2026-12-03 | Principal components maps rebuilt on the text-keyed vectors | v1.0.0 |
| v2.4 | 2026-12-03 | Vectors for the relevant sentences that had none | v1.0.0 |
| v2.3 | 2026-12-02 | Vectors at top level, keyed by text | v1.0.0 |
| v2.2 | 2026-12-01 | Gemma labelling round: labels for every row | v1.0.0 |
| v2.1 | 2026-11-28 | LFM2.5 round: one decisions file, raw outputs in four shards | v1.0.0 |
| v2.0 | 2026-11-28 | Labels moved from the rows to a `labels/` folder | v1.0.0 |
| v1.6 | 2026-11-26 | Principal components section reworded | v1.0.0 |
| v1.5 | 2026-11-23 | Principal components section: maps and method in plain terms | v1.0.0 |
| v1.4 | 2026-11-16 | Principal components maps of the relevant sentences | v1.0.0 |
| v1.3 | 2026-11-16 | `embeddings_en`: vectors of the English translations | v1.0.0 |
| v1.2 | 2026-11-16 | Sentence embeddings and polygon EUNIS label shares | v1.0.0 |
| v1.1 | 2026-11-16 | English translations (NLLB-200 3.3B) | v1.0.0 |
| v1.0 | 2026-10-24 | First release | none |

*Table: one row per Hub tag, newest first.*

## Citation

```bibtex
@misc{flandre2026georesetcorpus,
  author       = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Marcos, Diego and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain},
  title        = {GeoReSeT Corpus},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus}}
}
```
