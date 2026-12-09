---
license: [odbl, cc-by-sa-4.0, other]
pretty_name: GeoReSeT Corpus Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- en
tags:
- eunis
- habitat
- land-cover
- openstreetmap
- llm-evaluation
configs:
- config_name: eunis-sentences-yes-lfm-predictions
  data_files: eunis/sentences/yes/lfm/predictions.parquet
  default: true
- config_name: eunis-sentences-yes-lfm-metrics
  data_files: eunis/sentences/yes/lfm/metrics.parquet
- config_name: eunis-sentences-yes-lfm-knn-predictions
  data_files: eunis/sentences/yes/lfm/knn/predictions.parquet
- config_name: eunis-sentences-yes-lfm-knn-neighbours
  data_files: eunis/sentences/yes/lfm/knn/neighbours.parquet
- config_name: eunis-sentences-yes-lfm-knn-metrics
  data_files: eunis/sentences/yes/lfm/knn/metrics.parquet
- config_name: eunis-sentences-yes-lfm-knn-regions
  data_files: eunis/sentences/yes/lfm/knn/regions.parquet
- config_name: eunis-sentences-yes-lfm-places-predictions
  data_files: eunis/sentences/yes/lfm/knn_places/predictions.parquet
- config_name: eunis-sentences-yes-lfm-places-metrics
  data_files: eunis/sentences/yes/lfm/knn_places/metrics.parquet
- config_name: eunis-sentences-no-lfm-predictions
  data_files: eunis/sentences/no/lfm/predictions.parquet
- config_name: eunis-sentences-no-lfm-metrics
  data_files: eunis/sentences/no/lfm/metrics.parquet
- config_name: eunis-sentences-no-lfm-knn-predictions
  data_files: eunis/sentences/no/lfm/knn/predictions.parquet
- config_name: eunis-sentences-no-lfm-knn-neighbours
  data_files: eunis/sentences/no/lfm/knn/neighbours.parquet
- config_name: eunis-sentences-no-lfm-knn-metrics
  data_files: eunis/sentences/no/lfm/knn/metrics.parquet
- config_name: eunis-sentences-no-lfm-knn-regions
  data_files: eunis/sentences/no/lfm/knn/regions.parquet
- config_name: eunis-sentences-no-lfm-places-predictions
  data_files: eunis/sentences/no/lfm/knn_places/predictions.parquet
- config_name: eunis-sentences-no-lfm-places-metrics
  data_files: eunis/sentences/no/lfm/knn_places/metrics.parquet
- config_name: eunis-sentences-yes-gemma-predictions
  data_files: eunis/sentences/yes/gemma/predictions.parquet
- config_name: eunis-sentences-yes-gemma-metrics
  data_files: eunis/sentences/yes/gemma/metrics.parquet
- config_name: eunis-sentences-yes-gemma-knn-predictions
  data_files: eunis/sentences/yes/gemma/knn/predictions.parquet
- config_name: eunis-sentences-yes-gemma-knn-neighbours
  data_files: eunis/sentences/yes/gemma/knn/neighbours.parquet
- config_name: eunis-sentences-yes-gemma-knn-metrics
  data_files: eunis/sentences/yes/gemma/knn/metrics.parquet
- config_name: eunis-sentences-yes-gemma-knn-regions
  data_files: eunis/sentences/yes/gemma/knn/regions.parquet
- config_name: eunis-sentences-yes-gemma-places-predictions
  data_files: eunis/sentences/yes/gemma/knn_places/predictions.parquet
- config_name: eunis-sentences-yes-gemma-places-metrics
  data_files: eunis/sentences/yes/gemma/knn_places/metrics.parquet
- config_name: eunis-sentences-no-gemma-predictions
  data_files: eunis/sentences/no/gemma/predictions.parquet
- config_name: eunis-sentences-no-gemma-metrics
  data_files: eunis/sentences/no/gemma/metrics.parquet
- config_name: eunis-sentences-no-gemma-knn-predictions
  data_files: eunis/sentences/no/gemma/knn/predictions.parquet
- config_name: eunis-sentences-no-gemma-knn-neighbours
  data_files: eunis/sentences/no/gemma/knn/neighbours.parquet
- config_name: eunis-sentences-no-gemma-knn-metrics
  data_files: eunis/sentences/no/gemma/knn/metrics.parquet
- config_name: eunis-sentences-no-gemma-knn-regions
  data_files: eunis/sentences/no/gemma/knn/regions.parquet
- config_name: eunis-sentences-no-gemma-places-predictions
  data_files: eunis/sentences/no/gemma/knn_places/predictions.parquet
- config_name: eunis-sentences-no-gemma-places-metrics
  data_files: eunis/sentences/no/gemma/knn_places/metrics.parquet
- config_name: worldcover-sentences-yes-lfm-predictions
  data_files: worldcover/sentences/yes/lfm/predictions.parquet
- config_name: worldcover-sentences-yes-lfm-metrics
  data_files: worldcover/sentences/yes/lfm/metrics.parquet
- config_name: eunis-photos-lfm-predictions
  data_files: eunis/photos/lfm/predictions.parquet
- config_name: eunis-photos-lfm-metrics
  data_files: eunis/photos/lfm/metrics.parquet
- config_name: eunis-photos-lfm-knn-predictions
  data_files: eunis/photos/lfm/knn/predictions.parquet
- config_name: eunis-photos-lfm-knn-neighbours
  data_files: eunis/photos/lfm/knn/neighbours.parquet
- config_name: eunis-photos-lfm-knn-metrics
  data_files: eunis/photos/lfm/knn/metrics.parquet
- config_name: eunis-photos-lfm-knn-regions
  data_files: eunis/photos/lfm/knn/regions.parquet
---

# GeoReSeT Corpus Assessment

![The eval: corpus sentences and photo captions go to a predictor (LLM or nearest neighbours) and to the land-cover map at their place (EUNIS or WorldCover); F1 with 95% intervals compares the two, per source, place, label and language.](assets/pipeline.png)

> **Can a language model tell what the land looks like from one sentence, or one photo caption, about a place?** 18 graded answers from 6 runs, scored against two land-cover maps.

[GeoReSeT](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) collects texts tied to places on Earth: sentences from OpenStreetMap and the web, and captions of [geotagged photos](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). This dataset measures how much those texts say about the land there. A language model, [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), reads one text and names the land classes of its place; a nearest-neighbour method does the same with no language model. Both are scored against two independent maps: [EUNIS habitats](https://zenodo.org/records/16985100) for Europe and [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) for the world.

## Results

F1 at level 1 (0 to 1, higher is better) of the best pool of each eval, with 95% bootstrap intervals. The baseline always answers the most common true class.

| Eval and best pool | Language model, micro F1 | Macro F1 | Nearest neighbours, micro F1 | Macro F1 | Baseline, micro F1 | Macro F1 |
|---|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.100 | 0.010 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| EUNIS habitats, photo captions<br>*LFM3-VL-2B captions* | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.100 | 0.010 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| WorldCover land cover, corpus sentences<br>*LFM2.5-2.6B, describes land use* | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | - | - | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

- **The language model beats the baseline on macro F1 in 0 of 3 evals**, and on micro F1 in 0.
- **Nearest neighbours, with no language model, beat it on micro F1 in 0 of 2 evals.**
- **Sentences labelled as describing land use against the others**: micro F1 +0.000 to +0.000 against the other sentences, per eval and labeller.

## Use it

```python
from datasets import load_dataset

answers = load_dataset("NoeFlandre/GeoReSeT-Corpus-Assessment", "eunis-sentences-yes-lfm-predictions", split="train")
```

One folder per run, each with its own card. Every file is a config named after its folder and file, slashes as hyphens: `<folder>-predictions`, `<folder>-metrics`, `<folder>-knn-predictions` and so on. To read many files, download the repository once with `snapshot_download` and read them locally.

## How it works

- **Texts.** English corpus sentences from [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) at tag `v2.2` (revision `2d89d7c`, unless the folder table names another), linked to one OpenStreetMap polygon and split by a labelling model (LFM2.5-2.6B or Gemma 4 E4B-it) into those that describe land use (`yes`) and the others (`no`); the same sentences machine-translated from other languages; and captions by Gemma 4 E4B-it and LFM3-VL-2B of the same photos, from [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) at tag `v2.0` (revision `f5e6790`), whose captions are those of `67fb36d`, the revision the photo results were computed at and the folder table names, which no longer exists.
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** 100,000 texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed 42).
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`Qwen/Qwen3.5-9B` at `c202236`, `vllm==0.34.0`).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution 2, 20% of regions held out), by [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings; a class wins with 50% of the votes. k in 1, 5, 10, 25, 50; the table shows the best.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. EUNIS is a three-level tree, scored at every level; WorldCover has one level. Intervals: 1,000 bootstrap resamples of the texts; overlapping intervals are not told apart.

## More results

<details>
<summary>Every pool and method, at every level</summary>

### EUNIS habitats, corpus sentences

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

### EUNIS habitats, photo captions

| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |
|---|---|---|---|---|---|---|---|
| LFM3-VL-2B captions | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

### WorldCover land cover, corpus sentences

| Pool | Method | Micro F1 | Macro F1 |
|---|---|---|---|
| LFM2.5-2.6B, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

</details>

<details>
<summary>Does the land-use label matter?</summary>

### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

| Eval | Labeller | Micro F1, yes | Micro F1, no | Difference | Macro F1, yes | Macro F1, no | Difference |
|---|---|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences | LFM2.5-2.6B | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |
| EUNIS habitats, corpus sentences | Gemma 4 E4B-it | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |

</details>

<details>
<summary>The folders</summary>

| Folder | Eval | Texts | In the pool | Labelled or captioned by | Source revision |
|---|---|---|---|---|---|
| [`eunis/sentences/yes/lfm/`](eunis/sentences/yes/lfm/README.md) | EUNIS habitats, corpus sentences | describes land use | 10 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/sentences/no/lfm/`](eunis/sentences/no/lfm/README.md) | EUNIS habitats, corpus sentences | does not | 20 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/sentences/yes/gemma/`](eunis/sentences/yes/gemma/README.md) | EUNIS habitats, corpus sentences | describes land use | 30 | Gemma 4 E4B-it | `2d89d7c` |
| [`eunis/sentences/no/gemma/`](eunis/sentences/no/gemma/README.md) | EUNIS habitats, corpus sentences | does not | 35 | Gemma 4 E4B-it | `2d89d7c` |
| [`worldcover/sentences/yes/lfm/`](worldcover/sentences/yes/lfm/README.md) | WorldCover land cover, corpus sentences | describes land use | 10 | LFM2.5-2.6B | `2d89d7c` |
| [`eunis/photos/lfm/`](eunis/photos/lfm/README.md) | EUNIS habitats, photo captions | photo captions | 10 | LFM3-VL-2B | `f5e6790` |

</details>

<details>
<summary>Maps</summary>

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, describes land use

![Where the sample is: texts per H3 cell](eunis/sentences/yes/lfm/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/lfm/assets/knn_split.png)

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, does not

![Where the sample is: texts per H3 cell](eunis/sentences/no/lfm/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/lfm/assets/knn_split.png)

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, describes land use

![Where the sample is: texts per H3 cell](eunis/sentences/yes/gemma/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/gemma/assets/knn_split.png)

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, does not

![Where the sample is: texts per H3 cell](eunis/sentences/no/gemma/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/gemma/assets/knn_split.png)

### WorldCover land cover, corpus sentences: LFM2.5-2.6B, describes land use

![Where the sample is: texts per H3 cell](worldcover/sentences/yes/lfm/assets/worldmap.png)

### EUNIS habitats, photo captions: LFM3-VL-2B captions

![Where the sample is: texts per H3 cell](eunis/photos/lfm/assets/worldmap.png)
![The places (polygons) of the sample](eunis/photos/lfm/assets/polygons.png)
![Neighbour and test regions](eunis/photos/lfm/assets/knn_split.png)

</details>

<details>
<summary>Data fields</summary>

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
| `prompt_version`, `model_id`, `model_revision`, `dataset_revision`, `seed`, `engine`, `gpu`, `created_at` | Run details: prompt, model, source, seed, engine, GPU, time |

</details>


## Pending

Runs that are not published yet. This card is updated as they land.

- A run still to come

## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **One model, one prompt**, zero-shot. Other models or prompts may score differently.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in each folder's card.

## License

Results and code are released for research; the code is MIT ([GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) and the [photo dataset card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and the latest [code release](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/releases) when it was written.

| Hub tag | Date | Change | Latest code release |
|---|---|---|---|
| v1.1 | 2026-12-04 | Record each sentence pool's corpus revision and full pool size | v1.0.0 |
| v1.0 | 2026-12-02 | Publish the land-use pools, the labelling comparison and the comparison card | none |

## Citation

```bibtex
@misc{flandre2026georesetassessment,
  author       = {Flandre, No{\'e}},
  title        = {GeoReSeT Corpus Assessment},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment}}
}
```
