---
license:
- odbl
- cc-by-sa-4.0
- cc-by-4.0
- other
pretty_name: GeoReSeT Corpus Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- eng
tags:
- eunis
- habitat
- land-cover
- worldcover
- openstreetmap
- geospatial
configs:
- config_name: llm_predictions
  data_files:
  - eunis/photos/lfm3_vl/llm/predictions.parquet
  - eunis/sentences/no/gemma4/llm/predictions.parquet
  - eunis/sentences/no/lfm25/llm/predictions.parquet
  - eunis/sentences/yes/gemma4/llm/predictions.parquet
  - eunis/sentences/yes/lfm25/llm/predictions.parquet
  - worldcover/sentences/yes/lfm25/llm/predictions.parquet
  default: true
- config_name: knn_predictions
  data_files:
  - eunis/photos/lfm3_vl/knn/predictions.parquet
  - eunis/sentences/no/gemma4/knn/predictions.parquet
  - eunis/sentences/no/lfm25/knn/predictions.parquet
  - eunis/sentences/yes/gemma4/knn/predictions.parquet
  - eunis/sentences/yes/lfm25/knn/predictions.parquet
---

# GeoReSeT Corpus Assessment

**How much does a short text say about the land at its place?** This dataset measures the land signal in geolocated text: sentences of the [GeoReSeT Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), each tied to an OpenStreetMap polygon, and captions of [GeoReSeT geotagged photos](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). Each text is set against two independent maps at its place, [EUNIS habitats](https://zenodo.org/records/16985100) in Europe and [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) worldwide, and two predictors that read only the text try to name the classes there: nearest neighbours over text embeddings, and a zero-shot language model. Their F1, set against a majority-class baseline and a location-only baseline that never reads the text, is the signal. The predictors are probes of the text, not the object of the evaluation.

From a text to the EUNIS habitat and the WorldCover land cover at its place:

![The evaluation: corpus sentences and photo captions go to two predictors, nearest neighbours and a language model; their classes are checked against the EUNIS or WorldCover map at the text's place, and F1 with 95% intervals scores the match.](assets/pipeline.png)

*Figure: the evaluation, step by step; [How the evaluation works](#how-the-evaluation-works) gives each step.*

- **Texts:** 18 scored texts in 6 pools of up to 100,000, at Corpus tag `v2.2` and photos tag `v2.0`. The scores describe these releases and are not recomputed for later ones: later Corpus releases repair failed labels and add sentences, so pools drawn from them would differ; the photos and captions scored here are unchanged in later photo releases.
- **Targets:** EUNIS habitats, a three-level class tree scored at each level, and WorldCover land cover, one level.
- **Predictors:** nearest neighbours over [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings, learning from texts of other regions; [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), zero-shot.
- **Baselines:** the majority class; nearest neighbours by location alone, which never read the text.
- **Scores:** micro and macro F1 with 95% bootstrap intervals; every answer and score is in the dataset.

## Results

Level-1 F1 (0 to 1, higher is better) of the best pool of each eval, the one where the language model scores highest. *Words add* is nearest neighbours by text minus by location, on the same test texts, with its 95% paired bootstrap interval: what the words say beyond where the text is.

Micro F1 at level 1:

| Eval and best pool | Majority class | Location only | Text, nearest neighbours | Words add | Text, language model |
|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 1.000 | - | 0.100 | - | 0.500 |
| EUNIS habitats, photo captions<br>*LFM3-VL-2B captions* | 1.000 | - | 0.100 | - | 0.500 |
| WorldCover land cover, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 1.000 | - | - | - | 0.500 |

*Table: one row per eval, its best pool in italics; level-1 micro F1 (0 to 1). Location only and nearest neighbours score the texts of the held-out regions, the other columns the whole sample; 'Words add' has its 95% paired bootstrap interval in brackets. Every other score has its 95% bootstrap interval in the `results` config, none of them wider than ±0.500.*

Macro F1 at level 1:

| Eval and best pool | Majority class | Location only | Text, nearest neighbours | Words add | Text, language model |
|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 1.000 | - | 0.010 | - | 0.500 |
| EUNIS habitats, photo captions<br>*LFM3-VL-2B captions* | 1.000 | - | 0.010 | - | 0.500 |
| WorldCover land cover, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 1.000 | - | - | - | 0.500 |

*Table: one row per eval, its best pool in italics; level-1 macro F1 (0 to 1). Location only and nearest neighbours score the texts of the held-out regions, the other columns the whole sample; 'Words add' has its 95% paired bootstrap interval in brackets. Every other score has its 95% bootstrap interval in the `results` config, none of them wider than ±0.500.*

- **The texts carry signal about the land.** On macro F1, which weighs every class alike, the language model beats the majority class in 0 of 3 evals, nearest neighbours in 0 of 2.
- **Two ways to read a text.** Nearest neighbours, which learn from texts of other regions, score above the zero-shot language model, which learns nothing, on micro F1 in 0 of 2 evals.
- **Sentences labelled as describing land use against the others**: micro F1 +0.000 to +0.000 against the other sentences, per eval and labeller.

## Using the data

```python
from datasets import load_dataset

scores = load_dataset("NoeFlandre/GeoReSeT-Corpus-Assessment", split="train")  # the `results` config
answers = load_dataset("NoeFlandre/GeoReSeT-Corpus-Assessment", "llm_predictions", split="train")
eunis = answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == ("eunis", "yes", "lfm25-dspark-p2fb4856"))
```

Three configs:

- `results` (the default): every score in one table, one row per pool, `method` (`llm` for the language model, `knn` for nearest neighbours per text, `knn_places` for nearest neighbours per place), `k` (empty for `llm`) and `level`, with the `texts` scored, micro and macro F1 with the ends of their 95% interval (`_low`, `_high`: percentiles of 1,000 bootstrap resamples of the texts scored), the same for the `baseline` (always the most common true class, named in `baseline`), and `labels`, the number of classes macro F1 averages over (every class in the truth or the answers at that level). `texts` is the whole sample for `llm`; `knn` and `knn_places` score only their test texts or places, those in the 20% of held-out regions (2 to 2 texts per pool).
- `llm_predictions`: the language model's answer to every text.
- `knn_predictions`: the nearest neighbours' answer to every test text.

Every row starts with the columns that name its pool and inputs: `task`, `unit`, `pool` (empty for photos), `labelling_round` (sentences) or `captioner` (photos), `source_dataset` and `source_revision`, `model` and `model_revision` (the model that answers). To read many files, download the repository once with `snapshot_download` and read them locally.

## Dataset structure

One folder per pool, `<task>/sentences/<pool>/<labeller>/` or `<task>/photos/<captioner>/`: for example `eunis/sentences/yes/lfm25/` holds the EUNIS eval of the sentences LFM2.5-2.6B labelled as describing land use, and `worldcover/photos/gemma4/` the WorldCover eval of the Gemma 4 captions. Each folder has its card and `summary.json`, then one subfolder per method, each with its answers (`predictions.parquet`) and scores (`metrics.parquet`): `llm/` the language model, `knn/` and `knn_places/` the nearest neighbours per text and per place, `location/` and `location_places/` the same by location only. `analyses/` holds the slices (scores by source, noise filters, landscape score, shared sentences) and `assets/` the folder's maps; each folder card lists its files. `results/` holds the default config; `assets/` the figures of this card.

<details>
<summary>The folders</summary>

Each run's folder on the Hub, with its eval, its texts and the model that labelled or captioned them:

| Folder | Eval | Texts | In the pool | Labelled or captioned by | Source revision |
|---|---|---|---|---|---|
| [`eunis/sentences/yes/lfm25/`](eunis/sentences/yes/lfm25/README.md) | EUNIS habitats, corpus sentences | describes land use | 10 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/sentences/no/lfm25/`](eunis/sentences/no/lfm25/README.md) | EUNIS habitats, corpus sentences | does not | 20 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/sentences/yes/gemma4/`](eunis/sentences/yes/gemma4/README.md) | EUNIS habitats, corpus sentences | describes land use | 30 | Gemma 4 E4B-it | `2d89d7c` |
| [`eunis/sentences/no/gemma4/`](eunis/sentences/no/gemma4/README.md) | EUNIS habitats, corpus sentences | does not | 35 | Gemma 4 E4B-it | `2d89d7c` |
| [`worldcover/sentences/yes/lfm25/`](worldcover/sentences/yes/lfm25/README.md) | WorldCover land cover, corpus sentences | describes land use | 10 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/photos/lfm3_vl/`](eunis/photos/lfm3_vl/README.md) | EUNIS habitats, photo captions | photo captions | 10 | LFM3-VL-2B | `f5e6790` |

*Table: one row per folder; 'In the pool' counts the texts the sample was drawn from; the source revision is the commit of the dataset the texts were read at.*

</details>

<details>
<summary>Data fields</summary>

The columns of the `llm_predictions` config:

| Column | Meaning |
|---|---|
| `id` | Sentence id in the source corpus |
| `text` | The sentence given to the model |
| `region` | Region of the source corpus |
| `polygon_id` | OpenStreetMap polygon the sentence describes |
| `cell` | H3 cell (resolution 5) used for sampling |
| `lat` | Latitude of the place |
| `lon` | Longitude of the place |
| `round` | Sampling round of the sentence in its cell |
| `position` | Position in the sampling order (0 to 99,999) |
| `gold_codes` | True classes, as EUNIS map codes |
| `gold_identifiers` | True classes, as EUNIS identifiers |
| `raw_output` | Full model answer |
| `finish_reason` | `stop` (answer ended) or `length` (cut at the token limit) |
| `predicted` | Classes the model named that exist in the list |
| `invalid` | Names the model gave that are not in the list |
| `parse_error` | Empty, `truncated` or `no_final_line` |
| `prompt_version`, `model`, `model_revision`, `source_revision`, `seed`, `engine`, `gpu`, `created_at` | Run details: prompt, model, source, seed, engine, GPU, time |

*Table: one row per column or group of columns, with what it holds.*

</details>


## How the evaluation works

- **Texts.** English corpus sentences from [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) at tag `v2.2` (revision `2d89d7c`, unless the folder table names another), linked to one OpenStreetMap polygon and split by a labelling model (LFM2.5-2.6B or Gemma 4 E4B-it) into those that describe land use (`yes`) and the others (`no`); the same sentences machine-translated from other languages; and captions by Gemma 4 E4B-it and LFM3-VL-2B of the same photos, from [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) at tag `v2.0` (revision `f5e6790`). The photo results were computed at revision `67fb36d`, which the folder table names; the history rewrite of `v2.0` removed that revision, and its captions are the ones at `v2.0`.
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** 100,000 texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed 42).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution 2, 20% of regions held out), by [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings; a class wins with 50% of the votes. k in 1, 5, 10, 25, 50; the tables show the best. Per place, a polygon's texts are pooled into one vector.
- **Location only.** The same test with the text never read: each test text takes the classes of the k training texts closest on the map. The gap to nearest neighbours by text is what the words add.
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`Qwen/Qwen3.5-9B` at `c202236`, `vllm==0.34.0`).
- **Majority class.** Always answers the most common true class of the texts scored.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. Intervals: 1,000 bootstrap resamples of the texts; overlapping intervals are not told apart.
- **Models.** Folders and the `captioner` column name the labelling and captioning models by alias: `gemma4` is [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it), `lfm25` is [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) and `lfm3_vl` is [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B), at the revisions the source datasets' cards give.

## Detailed results

Every table behind the results, and the analyses run on the published answers, each folded under its question.

<details>
<summary>Every pool and method, at every level</summary>

### EUNIS habitats, corpus sentences

Micro and macro F1 (0 to 1, higher is better) of each pool and method, with 95% bootstrap intervals:

| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |
|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| LFM2.5-2.6B, does not | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| Gemma 4 E4B-it, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| Gemma 4 E4B-it, does not | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

*Table: one row per method of each pool, each cell F1 with its 95% interval in brackets; L1 to L3 are the levels of the class tree; the nearest neighbours use the k with the best micro F1 at level 1.*

### EUNIS habitats, photo captions

Micro and macro F1 (0 to 1, higher is better) of each pool and method, with 95% bootstrap intervals:

| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |
|---|---|---|---|---|---|---|---|
| LFM3-VL-2B captions | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

*Table: one row per method of each pool, each cell F1 with its 95% interval in brackets; L1 to L3 are the levels of the class tree; the nearest neighbours use the k with the best micro F1 at level 1.*

### WorldCover land cover, corpus sentences

Micro and macro F1 (0 to 1, higher is better) of each pool and method, with 95% bootstrap intervals:

| Pool | Method | Micro F1 | Macro F1 |
|---|---|---|---|
| LFM2.5-2.6B, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

*Table: one row per method of each pool, each cell F1 with its 95% interval in brackets.*

</details>

<details>
<summary>Does the land-use label matter?</summary>

### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

| Eval | Labeller | Micro F1, yes | Micro F1, no | Difference | Macro F1, yes | Macro F1, no | Difference |
|---|---|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences | LFM2.5-2.6B | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |
| EUNIS habitats, corpus sentences | Gemma 4 E4B-it | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |

*Table: one row per eval and labeller; F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets; the difference is `yes` minus `no`.*

</details>

<details>
<summary>Maps</summary>

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, describes land use

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](eunis/sentences/yes/lfm25/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/lfm25/assets/knn_split.png)

*Figure: the number of sampled texts per H3 cell (resolution 5); the H3 regions (resolution 2) the nearest neighbours learn from and are tested on.*

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, does not

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](eunis/sentences/no/lfm25/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/lfm25/assets/knn_split.png)

*Figure: the number of sampled texts per H3 cell (resolution 5); the H3 regions (resolution 2) the nearest neighbours learn from and are tested on.*

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, describes land use

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](eunis/sentences/yes/gemma4/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/gemma4/assets/knn_split.png)

*Figure: the number of sampled texts per H3 cell (resolution 5); the H3 regions (resolution 2) the nearest neighbours learn from and are tested on.*

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, does not

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](eunis/sentences/no/gemma4/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/gemma4/assets/knn_split.png)

*Figure: the number of sampled texts per H3 cell (resolution 5); the H3 regions (resolution 2) the nearest neighbours learn from and are tested on.*

### WorldCover land cover, corpus sentences: LFM2.5-2.6B, describes land use

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](worldcover/sentences/yes/lfm25/assets/worldmap.png)

*Figure: the number of sampled texts per H3 cell (resolution 5).*

### EUNIS habitats, photo captions: LFM3-VL-2B captions

Where this pool's sample lies:

![Where the sample is: texts per H3 cell](eunis/photos/lfm3_vl/assets/worldmap.png)
![The places (polygons) of the sample](eunis/photos/lfm3_vl/assets/polygons.png)
![Neighbour and test regions](eunis/photos/lfm3_vl/assets/knn_split.png)

*Figure: the number of sampled texts per H3 cell (resolution 5); the polygons the texts are tied to; the H3 regions (resolution 2) the nearest neighbours learn from and are tested on.*

</details>


## Pending

Runs that are not published yet. This card is updated as they land.

- A run still to come

## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **Two probes of the signal.** One language model with one prompt, zero-shot, and one embedding model; other predictors may find more, so the scores are a lower bound on what a text says.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in the `results` config.
- **Pinned inputs.** The scores describe Corpus `v2.2` and photos `v2.0`, not later releases.

## License

The results are released for research; the code is MIT ([`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) and the [photo dataset card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). The [EUNIS habitat maps](https://zenodo.org/records/16985100) and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (WorldCover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/GeoReSeT/releases). From v2.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the release of the package's former repository, `GeoReSeT-Corpus-Assessment`, whose history is now part of GeoReSeT.

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v2.0 | 2026-12-11 | One naming across the GeoReSeT datasets: folders name models by alias (`lfm25`, `gemma4`, `lfm3_vl`), configs and figures are snake_case, the tables name the answering model `model` and `model_revision` once (`llm`, `llm_revision`, `model_id` and `dataset_revision` are gone), `CITATION.cff` and a STAC Collection at the root, every table's footer names the code commit that wrote it (`code_commit`), three configs instead of 23 (`results`, a new table of every score, then `predictions` and `knn_predictions`; every other table stays a file), a card rewritten around the land signal in a text (location-only baseline in the headline, the photo flags, no example-photo grid); also the WorldCover CC BY 4.0 credit, the photo revision sentence and the seven authors | [`assessment-v2.0`](https://github.com/NoeFlandre/GeoReSeT/releases/tag/assessment-v2.0) |
| v1.4 | 2026-12-10 | The Results say which corpus and photo releases the scores describe | v1.0.0 |
| v1.3 | 2026-12-09 | Every table and figure of the card has an intro sentence and a caption with its units | v1.0.0 |
| v1.2 | 2026-12-09 | One config per kind of table instead of one per file, each row tagged with its folder and inputs (source dataset and revision, labelling round or captioner, language model and revision); the per-file configs are gone | v1.0.0 |
| v1.1 | 2026-12-04 | Record each sentence pool's corpus revision and full pool size | v1.0.0 |
| v1.0 | 2026-12-02 | Publish the land-use pools, the labelling comparison and the comparison card | none |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

## Citation

```bibtex
@misc{flandre2026georesetassessment,
  author       = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Marcos, Diego and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain},
  title        = {GeoReSeT Corpus Assessment},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment}}
}
```
