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
---

# GeoReSeT Corpus Assessment: EUNIS habitats, corpus sentences: LFM2.5-2.6B, describes land use

How much does a sentence about a place tell about the habitat there? Three experiments on English sentences from the [GeoReSeT corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), all checked against the [EUNIS habitat map](https://zenodo.org/records/16985100):

1. **A language model reads each sentence** and names the habitat classes (3 sentences).
2. **Nearest neighbours per sentence:** each sentence takes the classes of the most similar sentences from other regions.
3. **Nearest neighbours per place:** the same, with all the sentences about a place pooled together.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** the classes that cover at least 10% of the place's OpenStreetMap polygon on the EUNIS habitat map.
- **Classes:** answers use the 3 most detailed classes of the map's legend: 1 level-3 classes (for example `MA211` Saltmarsh) plus 2 classes with no finer split (`URBAN`, `MA22`).
- **Levels:** EUNIS is a tree. Level 1 has 2 broad classes, level 2 has 2, level 3 has 1. Answers are scored at all three: at level 1, `MA211` counts as `MA2`. A class with no finer split keeps its name at every level.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones.
- **Baseline:** always answer the most common true class of the test set.
- **Intervals:** each score is followed by its 95% bootstrap interval in brackets (1,000 resamples of the texts with replacement, fixed seed). Two scores whose intervals overlap are not told apart.

## Sentences

- **Source:** [NoeFlandre/GeoReSeT-Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), revision `2d89d7c`.
- **Kept:** sentences written in English, marked as describing land use, and linked to exactly one polygon that has an EUNIS label: 10 sentences.
- **Sample:** each sentence gets its H3 cell (resolution 5, about 250 km²). Cells take turns: one sentence from every cell, then a second from every cell, and so on, in a fixed random order (seed 42). The first 3 sentences are kept. Any first part of this order is spread evenly over the map, so the first 1,000 or 10,000 rows are fair smaller samples.

## Experiment 1: a language model reads each sentence

[`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) read each sentence and named the habitat classes it thought the place has. The baseline here answers `MA211` (in 100% of sentences).

| Measure | Value |
|---|---|
| Sentences | 3 |
| True classes per sentence (average) | 1.00 |
| Classes named by the model per sentence (average) | 0.33 |
| Answers cut at 4,096 tokens (counted as empty) | 33% |

| Level | Model micro F1 | Model macro F1 | Baseline micro F1 | Baseline macro F1 |
|---|---|---|---|---|
| 1 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 2 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 3 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

**In short:** the model names fewer classes than the map shows (0.33 against 1.00 per sentence). It beats the one-word baseline on micro F1 at no level and on macro F1 at no level. Macro F1 favours the model because the baseline never names a rare class.

Scores on the first 1 sentences are in `llm/metrics.parquet`.

### Prompt

Zero-shot: no examples. The full list of 3 classes is in every prompt.

```text
[system]
You read one sentence about a place and name the EUNIS habitat classes of the area around that place. The sentence may be about a building, a business or an event: use any clue about the location (town or countryside, coast, mountains, forest, water, farmland) to infer the surrounding habitats. Most places have one to three classes. Name every class that is likely, even if the sentence does not state it. Use only identifiers from the list. Think briefly, in a few sentences, then end with one line: `FINAL: <identifiers separated by commas>`. Answer `FINAL: none` only if the sentence gives no clue at all about the place.

[user]
Habitat classes:
- URBAN: Built-up areas: towns, villages, industry, roads
- MA211: Littoral > Arctic > Saltmarsh
- MA22: Littoral > Atlantic
... (3 classes in total, one per line)
- MA22: Littoral > Atlantic

Sentence:
<sentence>
```

The last `FINAL:` line is read. Names not in the list are dropped (kept in `invalid`). An answer without a `FINAL:` line, or cut at the token limit, counts as empty.

### Settings

- **Model:** `Qwen/Qwen3.5-9B`, revision `c202236`, bfloat16.
- **Decoding:** greedy (always the most likely token), repetition penalty 1.1, up to 4,096 new tokens. The chat template's thinking mode is off, but the model still reasons briefly in its answer before the `FINAL:` line.
- **Engine:** `vllm==0.34.0`, on Grid'5000 GPUs.


## Experiment 2: nearest neighbours per sentence

No language model: each test sentence takes the habitat classes of the most similar sentences **from other regions**.

- **Regions:** the map is cut into H3 hexagons of resolution 2 (about 87,000 km²). 1 of 5 hexagons (20%, chosen at random with seed 42) are test regions.
- **Test:** the 2 sentences of experiment 1 that lie in test regions.
- **Neighbours:** the 1,500 pool sentences in the other regions. 7 more were left out because the same text is also in the test, and 3 more have no stored embedding.
- **Similarity:** cosine between the corpus's own sentence embeddings (`microsoft/harrier-oss-v1-0.6b`).
- **Vote:** a class is predicted when at least 50% of the k nearest neighbours have it; if none does, the most frequent one is.

| k | Micro F1 L1 | L2 | L3 | Macro F1 L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| 25 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
| 50 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
| Always `URBAN` | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

![Neighbour and test regions](assets/knn_split.png)

## Experiment 3: nearest neighbours per place

The same test as experiment 2, but per place instead of per sentence: a place is one OpenStreetMap polygon, described by **all** its sentences.

- **Places:** a place's vector is the mean of its sentences' vectors. Its true classes are the polygon's.
- **Test:** the 30 test places are the polygons of experiment 2's test sentences, each with every pool sentence it has in the test regions.
- **Neighbours:** 900 places in the other regions, built the same way; a test place is never a neighbour.
- **Vote and scoring:** as in experiment 2.

| k | Micro F1 L1 | L2 | L3 | Macro F1 L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| 25 | 0.350 | 0.450 | 0.550 | 0.010 | 0.020 | 0.030 |
| 50 | 0.600 | 0.700 | 0.800 | 0.010 | 0.020 | 0.030 |
| Always `URBAN` | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

Micro F1 at levels 1 and 3, by how many sentences a place has:

| Sentences per place | Places | k=25 | k=50 |
|---|---|---|---|
| 1 | 10 | 0.350 / 0.550 | 0.600 / 0.800 |
| 2-4 | 20 | 0.350 / 0.550 | 0.600 / 0.800 |

## Files

One subfolder per method, each with its answers and scores, then the analyses and maps:

| File | What it holds |
|---|---|
| `README.md` | This card. |
| `summary.json` | The pool's record: its eval, texts, labeller or captioner, sizes and source revision. |
| `llm/predictions.parquet` | The language model's answer to every text, in sampling order. |
| `llm/metrics.parquet` | Its micro and macro F1 with 95% intervals, per sample size and level, and the baseline. |
| `knn/predictions.parquet` | The classes of every test text, per k. |
| `knn/metrics.parquet` | Their scores, per k and level, with the baseline. |
| `knn/neighbours.parquet` | The nearest neighbours of each test text, with their similarity. |
| `knn/regions.parquet` | Each H3 region (resolution 2) and whether it is a test region. |
| `knn_places/predictions.parquet` | The classes of every test place, per k, with its number of texts. |
| `knn_places/metrics.parquet` | Their scores, per k, level and place size. |
| `assets/worldmap.png` | The sampled texts per H3 cell. |
| `assets/knn_split.png` | The regions the nearest neighbours learn from and are tested on. |

*Table: one row per file of this folder, with what it holds.*

The columns of `llm/predictions.parquet`:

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

*Table: one row per column of the language model's answers.*

## Limitations

- The truth comes from a modelled habitat map, not from the sentence. A sentence about a hotel may sit in a forest polygon.
- Experiment 1 uses one prompt, no examples and no tuning.
- Source texts keep their own licences (ODbL, CC-BY-SA 4.0 and others).

Code: [`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment).
