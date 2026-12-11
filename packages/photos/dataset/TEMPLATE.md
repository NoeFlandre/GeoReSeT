---
pretty_name: GeoReSeT geotagged photos
license: other
size_categories:
- 1M<n<10M
task_categories:
- image-to-text
- image-feature-extraction
language:
- eng
tags:
- geospatial
- street-level-imagery
- landscape
- image-captioning
- photos
configs:
- config_name: photos
  data_files: "data/*/*.parquet"
  default: true
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: iwildcam
  data_files: "data/iwildcam/*.parquet"
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: snapshotusa
  data_files: "data/snapshotusa/*.parquet"
- config_name: wikimedia
  data_files: "data/wikimedia/*.parquet"
- config_name: wildlife_insights
  data_files: "data/wildlife_insights/*.parquet"
- config_name: wildobs
  data_files: "data/wildobs/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: flags
  data_files: "flags/*/*.parquet"
- config_name: captions_gemma4
  data_files: "captions/gemma4/*/*.parquet"
- config_name: captions_lfm3_vl
  data_files: "captions/lfm3_vl/*/*.parquet"
- config_name: caption_embeddings_gemma4
  data_files: "caption_embeddings/gemma4/*/*.parquet"
- config_name: caption_embeddings_lfm3_vl
  data_files: "caption_embeddings/lfm3_vl/*/*.parquet"
---
# GeoReSeT geotagged photos

How the dataset is made, from photo links to the tables published here:

![How the dataset is made: photo links from eight platforms are stored, deduplicated and capped per H3 cell; SigLIP2 embeds and scores each photo, Gemma 4 E4B and LFM3-VL-2B caption it, Harrier embeds the captions; every table is published here, joined on the photo.](assets/pipeline.png)

*Figure: the pipeline, step by step; [How it was built](#how-it-was-built) gives the details of each step.*

[**Photos Explorer**](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer): browse the photos on a map
and compare their captions. [**GeoReSeT Corpus Assessment**](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment):
how well the captions recover the habitat and land cover under each photo. [**Code**](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos).

> **TL;DR.** {stored} geotagged outdoor photos from eight platforms (Flickr, Mapillary, Wikimedia, an iNaturalist
> landscape subset and four camera-trap collections), each with its coordinates and license, a SigLIP2 image
> embedding, a landscape score, two independent captions (Gemma 4 E4B and LFM3-VL-2B) with their text embeddings,
> and per-photo quality flags. Every table joins on `platform` and `photo_id`.

| | |
|---|---:|
| photos stored | **{stored}** of {photos} links ({share}) |
| photos with captions | **{caption_count}** |
| words of Gemma captions | **{caption_words_total}** |
| photos with an image embedding | **{embedded}** |
| 360° panoramas flagged | **{shape_flagged}** |

*Table: the dataset in numbers, as counts of links, photos and words.*

Statistics updated {generated}.

## Quick start

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "mapillary", split="train", streaming=True)
captions = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "captions_gemma4", split="train")
flags = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "flags", split="train")

flat = flags.filter(lambda row: not row["is_360"])  # then join on platform and photo_id
```

## What is inside

Each config is one table, and every table joins on `platform` and `photo_id`:

| config | one row per | content |
|---|---|---|
| `photos` (default), or one platform: `flickr`, `mapillary`, `wikimedia`, `inaturalist`, ... | photo | the image, coordinates, date, license and source link |
| `captions_gemma4`, `captions_lfm3_vl` | photo | a one-paragraph English description, by each model |
| `caption_embeddings_gemma4`, `caption_embeddings_lfm3_vl` | caption | a Harrier text embedding, 1,024 numbers |
| `embeddings` | photo | a SigLIP2 image embedding, 768 numbers |
| `scores` | photo | the landscape score, from 0 to 1 |
| `flags` | photo | `is_360`, location artifacts and `caption_similarity` |
| `index` | link | every link of the source table, stored or not, and why |

*Table: one row per config, with what one of its rows is and what it holds.*

`inaturalist` always means the landscape subset described below. `assets/` holds the figures of this card,
`meta/audits/` reports on the platforms, `sources/inaturalist/` the upstream iNaturalist selection, and
`explorer/` the sample the
[Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) reads (README inside). The [STAC Collection](stac/collection.json) gives the area and dates of the stored
photos, so that Earth-observation catalogues and tools such as pystac-client can find them; it is metadata only.

<details>
<summary>File layout</summary>

`data/<platform>/shard-NNNNN.parquet` holds about 40 MB of photos. The tables made from them are packed:
`shards-AAAAA-BBBBB.parquet` holds the rows of photo shards AAAAA to BBBBB, and its `shard` column names the photo
shard of each row as the index does (`<platform>/shard-NNNNN.parquet`). New rows may sit in single
`shard-NNNNN.parquet` files until the next pack. No file is larger than 50 MB. Shards are numbered in the order
they were added, so new photos never rename the files already published.

Caption folders are named by model: {models}. The files of `embeddings`, `scores` and
`caption_embeddings` name the model, its revision and the commit of the code that wrote them in their Parquet
footer (`model`, `model_revision`, `code_commit`); captions carry them on each row.

</details>

## Photos

The links and stored photos of each platform:

{platform_table}

*Table: one row per platform; links ('photos') and photos stored, as counts; the share of links stored; the median size of a stored image, in KB.*

Images are kept as downloaded (iNaturalist: the medium size, about 500 px). Coordinates, dates and licenses are
copied from the source table, not corrected: see the location flags below.

<details>
<summary>Why some links have no photo</summary>

Every link of the index, by the outcome of its download:

{status_table}

*Table: one row per download status, with its number of links; `ok` is a stored photo.*

</details>

### iNaturalist landscape subset

`inaturalist` holds the landscape selection (`contrast_ge_0_04`) of
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), copied
unchanged into [`sources/inaturalist/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/main/sources/inaturalist)
(README inside): {landscape_photos} photos, of which {landscape_stored} are stored, {landscape_refused} were refused by the host
(HTTP 404) and {landscape_not_attempted} were not downloaded. The source lists some photos twice, once per observation;
the dataset keeps one row per photo.

iNaturalist is the only platform filtered by a landscape score before download. The source embedded up to 1,000 random
photos per H3 cell (resolution 5) from their 240 px image with SigLIP2, scored them with its own `score_contrast`
(three landscape prompts against eight specimen prompts), and kept those at 0.04 or above, at most the best 1,000 per
H3 cell. Its embeddings, and so its `score_landscape`, come from that 240 px image, not from the stored one as on the
other platforms. Every other platform keeps its photos whatever their landscape score.

The other iNaturalist photos that the source scored, and their embeddings, are in
the source dataset, and in this dataset up to tag [`v2.2`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/v2.2).

## How it was built

1. **Links.** Public https photo links with coordinates from the GeoReSeT source photo table, deduplicated and
   capped per H3 cell.
2. **Download.** Each image is stored as it was served, with its row of the source table. The `index` keeps every
   link and why it has no photo.
3. **Image embedding and landscape score.** [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)
   embeds each photo (length 1, so a dot product is a cosine). The landscape score compares it with one positive
   prompt and 23 negative ones (see below).
4. **Captions.** Two vision-language models describe each photo in one English paragraph: the kind of image
   (photo, drawing, map...), the main ground cover in front, then the rest of the scene.
5. **Caption embeddings.** [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeds each caption.
6. **Flags.** Checks on the image shape, the coordinates, the date and the two captions add the `flags` table.
   No photo is removed.

All model steps ran on [Grid'5000](https://www.grid5000.fr) GPUs; every caption row keeps the prompt, model,
revision, sampling settings and token counts that produced it, and the code commit where it was recorded (3,491,216
Gemma rows from the first runs say `unknown`, and 6,301 `smoke`).

<details>
<summary>Caption models and settings</summary>

The two caption models and how they ran:

| | Gemma | LFM |
|---|---|---|
| config | `captions_gemma4` | `captions_lfm3_vl` |
| model | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it), revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B), revision `23387beda43c60310348e83e25f78f33c3140d3a` |
| serving | vLLM, bfloat16, 280 visual tokens per photo | vLLM 0.34.0, bfloat16, thinking off, 280 visual tokens per photo |
| new tokens | 1,024 | 1,024; the 311 captions cut there were generated again with 2,048, and 18 of them with 4,096 |
| sampling | temperature 1.0, top_p 0.95, top_k 64, seed from the photo | temperature 0.1, top_k 50, repetition penalty 1.1 |
| captions | {caption_count} | {lfm_caption_count} |
| words per caption | {caption_words_mean} on average ({caption_words_range}) | {lfm_caption_words_mean} on average ({lfm_caption_words_range}) |
| sentences per caption | {caption_sentences_mean} | {lfm_caption_sentences_mean} |

*Table: one column per caption model; counts and means are over all of its captions.*

Gemma, per platform:

{caption_length_table}

*Table: Gemma captions, one row per platform, then all; the captions as a count; words, characters, sentences and tokens per caption (means, and the median of words); the captions cut at their last token budget, as a count.*

LFM, per platform:

{lfm_caption_length_table}

*Table: LFM captions, one row per platform, then all; the captions as a count; words, characters, sentences and tokens per caption (means, and the median of words); the captions cut at their last token budget, as a count.*

Words are counted between spaces, sentences end with `.`, `!` or `?`. A caption that reached its token budget
(`max_new_tokens`) has `finish_reason` `length`.

Caption embeddings: microsoft/harrier-oss-v1-0.6b, 1,024 numbers, last-token pooling, L2-normalised, float16,
computed behind the GeoReSeT corpus instruction `Instruct: Identify the land use or land cover described`.

</details>

<details>
<summary>Landscape score</summary>

`score_landscape` is the positive probability ("a photo of a landscape") times one minus the largest of 23
negative probabilities (animals, plants and people close up, text, signs, maps, views from a car, blurred or dark
photos, indoor scenes, and similar). Each probability is sigmoid(scale × cosine + bias) with the model's scale and
bias; the negatives are standardised on a sample of 54,082 photos from the eight platforms (prompt set
`landscape-v3`). Most scores are very small. The thresholds below are the 25th, 50th, 75th, 90th, 95th and 99th
percentiles of each platform:

{landscape_score_table}

*Table: one row per platform; the scored photos as a count; its six thresholds (scores from 0 to 1, the percentiles above); the photos at or above each threshold, as counts.*

Six random photos per score band, highest band on top, for
[Flickr](assets/scores_landscape_flickr.jpg), [Mapillary](assets/scores_landscape_mapillary.jpg),
[Wikimedia](assets/scores_landscape_wikimedia.jpg), [iNaturalist](assets/scores_landscape_inaturalist.jpg),
[WildObs](assets/scores_landscape_wildobs.jpg), [Wildlife Insights](assets/scores_landscape_wildlife_insights.jpg),
[iWildCam](assets/scores_landscape_iwildcam.jpg) and [Snapshot USA](assets/scores_landscape_snapshotusa.jpg).

![Landscape score, mapillary](assets/scores_landscape_mapillary.jpg)

*Figure: six random Mapillary photos per landscape-score band, the highest band on top.*

</details>

## Flags

`flags` has one row per stored photo. Nothing is filtered out of the other configs: join on `platform` and
`photo_id` and keep what you need.

### 360° panoramas: `is_360`

A photo is a 360 when it is at least 400 px wide and twice as wide as high ({shape_candidates} photos), and its
left and right edges join like a full-turn picture: its `edge_score` (the difference between its two edge columns,
over the typical difference between neighbouring columns) is at most {shape_threshold}. That threshold is the 98th
percentile of the edge scores of Mapillary's 2:1 photos, which are its 360° captures, so no photo was labelled by
hand. One rule holds for every platform; a few unusual 2:1 pictures elsewhere (spectrograms, for one) may pass.

{shape_table}

*Table: one row per platform; the stored photos checked, the 2:1 candidates among them and the 360s flagged, as counts; the 360s' share of the photos checked.*

### Location artifacts

Each check reads only `lat`, `lon`, `captured_at` and the Gemma caption, never the image.

| flag | rule |
|---|---|
| `bad_location` | Null Island, a coordinate exactly 0, or a broken GPS track: two photos of one platform within 5 s that share one coordinate (within 0.002°) while the other moves more than 0.05° |
| `coarse_location` | both coordinates rounded to 2 decimals or fewer, or to whole arcminutes, or one a whole degree |
| `stacked_location` | 10 or more photos of the platform on exactly the same point (`pile`) |
| `at_sea` | more than 20 km from the Natural Earth 1:10m coast (`sea_km`) |
| `aircraft_view` | the caption says the photo was taken from an aircraft or above the clouds |
| `not_photo` | the caption says the image is a map, drawing, scan or other non-photograph |
| `bad_timestamp` | `captured_at` missing, unreadable, in the future, or a camera default date |

*Table: one row per location flag, with the rule that sets it.*

How many photos each flag marks:

{location_table}

*Table: one row per flag; the photos it marks, as a count and as a share of the photos it could check.*

iNaturalist dates have no time of day, so its photos get no track check. The two caption flags come from a list of
phrases: expect some misses and some false hits.

### Caption agreement: `caption_similarity`

The cosine of the photo's Gemma and LFM caption embeddings: how alike its two captions are. It is a number, not a
flag; null without both captions.

## Results

These are measurements, reported without a recommendation.

### How alike are the two captions?

How alike the two captions of a photo are, against those of two random photos:

![Histogram of the cosine between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform](assets/caption_similarity_histogram.png)

*Figure: histogram of the cosine (−1 to 1) between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform.*

Over 8,905,584 photos (v2.0), the two captions of a photo score 0.862 on average, against 0.726 for the captions of
two random photos of the same platform.

| platform | photos | mean | median | 5th percentile | random pairs, mean |
|---|---:|---:|---:|---:|---:|
| inaturalist | 2,187,097 | 0.876 | 0.883 | 0.798 | 0.730 |
| snapshotusa | 8,271 | 0.872 | 0.879 | 0.790 | 0.786 |
| wikimedia | 765,178 | 0.868 | 0.875 | 0.783 | 0.700 |
| flickr | 2,537,997 | 0.867 | 0.875 | 0.775 | 0.683 |
| iwildcam | 657 | 0.864 | 0.870 | 0.786 | 0.782 |
| wildobs | 4,542 | 0.862 | 0.868 | 0.788 | 0.791 |
| wildlife_insights | 696 | 0.860 | 0.872 | 0.762 | 0.754 |
| mapillary | 3,401,146 | 0.847 | 0.853 | 0.752 | 0.760 |

*Table: one row per platform; the photos with both captions, as a count; the cosine of a photo's two caption embeddings (mean, median, 5th percentile) and of random pairs of photos of the same platform (mean).*

The ten most similar pairs describe plain scenes (snow, a cemetery, a station); the ten least similar are all charts
or text graphics, which Gemma calls non-photographs while LFM describes a landscape. Opening of each caption:

<details>
<summary>The ten most and ten least similar pairs</summary>

The ten pairs with the highest similarity, then the ten with the lowest:

| pair | platform | photo | similarity | Gemma | LFM |
|---|---|---|---:|---|---|
| most | inaturalist | `386689142` | 0.982 | This is a real-world photograph depicting a scene dominated by broadleaved trees in the foreground center … | This is a real-world photograph capturing a scene dominated by broadleaved trees with dense green foliage … |
| most | flickr | `47948827713` | 0.981 | This is a real-world photograph capturing a tranquil wetland scene where water is the predominant foreground … | The scene captures a real-world photograph of a tranquil wetland environment, where the dominant cover in the … |
| most | flickr | `52599883225` | 0.981 | The scene is a piece of real-world photography showing a wintry railway environment, where the ground cover … | The scene depicts real-world photography. The dominant cover in the foreground and center is snow/ice … |
| most | flickr | `53384455071` | 0.980 | This is a real-world photograph capturing a lush, tropical coastal scene where the dominant ground cover in … | This is a real-world photograph capturing a tropical coastal environment where the scene depicts a lush green … |
| most | flickr | `52228964291` | 0.979 | This is real-world photography depicting a cemetery landscape under a clear, bright sky. The dominant ground … | This is a real-world photograph depicting a cemetery scene under a clear blue sky, with the dominant cover in … |
| most | inaturalist | `731507505` | 0.979 | This appears to be a photograph of a natural scene dominated by a dense mass of broadleaved trees occupying … | The scene captures a real-world outdoor setting featuring a photograph taken during daylight hours under a … |
| most | flickr | `49045704922` | 0.979 | This is a real-world photograph depicting a cemetery scene dominated by fallen brown leaves covering the … | This is a real-world photograph capturing a cemetery scene during autumn, where the ground-level view is … |
| most | wikimedia | `e1c268944b2964e0` | 0.978 | This is real-world photography capturing a railway station environment with a substantial presence of built … | The scene depicts real-world photography, with the dominant cover in the foreground and center being a built … |
| most | mapillary | `4082615958472500` | 0.978 | The scene is real-world photography depicting a built surface environment where the foreground is dominated … | The scene depicts real-world photography. The dominant cover in the foreground/center is a built surface … |
| most | flickr | `52619748457` | 0.978 | This is a real-world photograph capturing a winter scene dominated by snow and ice covering the ground in the … | The scene depicts real-world photography. The dominant cover in the foreground and center is snow/ice … |
| least | flickr | `54039455462` | 0.414 | This is a graph displaying meteorological data over time, showing temperature and relative humidity … | The scene depicts a real-world photograph capturing a ground-level view of a cultivated agricultural field … |
| least | flickr | `48745948047` | 0.437 | The image medium is a close-up indoor sign or object displaying camera settings, not a photograph of a … | The scene depicts a real-world photograph, with the dominant cover being a dense forest of broadleaved trees … |
| least | flickr | `18195160742` | 0.439 | The image is a text graphic displaying an error message against a blue background, indicating that a computer … | The scene depicts a real-world photograph capturing a ground-level view of a landscape dominated by a uniform … |
| least | flickr | `52197663144` | 0.442 | This is a text graphic featuring a customer review presented on a white background. The primary content is … | The scene depicts a real-world photograph capturing a ground-level view of a cultivated agricultural field … |
| least | flickr | `55167277079` | 0.446 | This image depicts a technical data visualization, not a real-world photograph of a landscape. The display … | The scene depicts a real-world photograph capturing a ground-level view of a landscape dominated by … |
| least | inaturalist | `221379669` | 0.448 | The scene is a digital display of instrument readings and a navigational overlay, not a photograph of a … | The scene depicts a real-world outdoor photograph taken during daylight hours, capturing a ground-level view … |
| least | flickr | `52011862912` | 0.449 | This is a text graphic presenting information about cosmetic dental procedures. The graphic is primarily … | The scene depicts a real-world photograph of a tropical wetland environment, with dense green vegetation … |
| least | inaturalist | `530646527` | 0.451 | This image is a visual representation of an audio spectrum analyzer displaying sound intensity and frequency … | The scene depicts a real-world photograph taken from a ground-level perspective, capturing a landscape … |
| least | flickr | `19875997813` | 0.456 | This image is a text graphic presenting religious commentary. The visible content consists of lines of Arabic … | The scene depicts a real-world photograph, with the dominant cover being a cultivated agricultural field … |
| least | flickr | `15668639274` | 0.458 | A map depicting navigational charts is presented, showing a detailed area centered on an airport approach … | The scene depicts a real-world photograph of a coastal landscape featuring a sandy beach adjacent to a body … |

*Table: one row per photo; the cosine of its two caption embeddings, then the opening of each caption.*

</details>

Gemma does not call the image a photograph in the opening of 74,618 captions; LFM calls 97% of those images a
photograph. Low similarity finds them precisely but rarely: below 0.6 (2,178 photos) about half are such images,
yet they hold only 1.5% of the 74,618. `not_photo` (above) marks 17,989 photos, since its phrase list misses
openings such as "a text graphic" or "a close-up indoor sign". The opening counts as calling it a photograph when its
first 160 characters contain "photo"; a check of 15 captions, not a labelled sample.

Where on the map the two captions agree most:

![Mean caption similarity per H3 cell (resolution 4, cells with at least 10 photos)](assets/caption_similarity_map.png)

*Figure: the mean cosine of the two caption embeddings per H3 cell (resolution 4), cells with at least 10 photos.*

### 360° and flat photos in the Assessment evaluations

The published photo predictions of [GeoReSeT Corpus Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment),
re-scored on its Mapillary photos only: 3,967 of the 52,605 are 2:1 (7.5%, tagged 360 here by shape alone) and the
rest flat. Level-1 micro F1 in %, gap = 360 − flat with its 95% bootstrap interval (1,000 resamples); kNN at k = 10.
"Class mix" reweights the flat photos to the 360s' mix of gold classes; "same cells" keeps only the H3 cells
(resolution 5) that hold both kinds, which the WorldCover samples never do.

| task | captions | method | raw gap | class mix gap | same cells gap |
|---|---|---|---:|---:|---:|
| EUNIS | Gemma | LLM | −1.2 [−2.5, 0.1] | +0.5 [−0.8, 1.8] | +0.2 [−2.8, 2.9] |
| EUNIS | LFM | LLM | 0.0 [−1.4, 1.4] | +1.4 [0.1, 2.8] | +2.9 [−0.2, 5.8] |
| EUNIS | Gemma | kNN | −9.4 [−15.0, −4.3] | −4.6 [−10.1, 0.5] | +3.4 [−7.1, 13.6] |
| EUNIS | LFM | kNN | −7.5 [−13.0, −2.1] | −2.8 [−8.3, 2.8] | +6.7 [−3.7, 18.0] |
| WorldCover | Gemma | LLM | −1.9 [−3.0, −0.9] | −1.0 [−2.0, 0.0] | |
| WorldCover | LFM | LLM | +0.3 [−0.8, 1.3] | +0.5 [−0.7, 1.5] | |
| WorldCover | Gemma | kNN | +0.9 [−4.7, 6.2] | +3.7 [−1.9, 9.0] | |
| WorldCover | LFM | kNN | −0.1 [−5.0, 5.2] | +2.8 [−2.1, 8.1] | |

*Table: one row per task, captioner and method; level-1 micro F1 gaps (360 − flat) in percentage points, with their 95% bootstrap intervals in brackets; blank where no H3 cell holds both kinds.*

The LLM samples hold about 2,200 360s against 30,000 flat photos; the kNN test sets only 338 to 366 360s, hence
their wider intervals. The code and every comparison are in
[`meta/audits/shape360_eval/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/main/meta/audits/shape360_eval).

### Location flags in the Assessment evaluations

The same predictions, scored against the location audit's frozen flag lists, which the `flags` table grew out of. The
two are close but not identical: the frozen `coarse_location` list (about 23.7k photos) also counted photos near a
country centre, a rule the published column (20,298 photos) dropped. Dropping the photos of any one flag moves
level-1 macro F1 by at most 0.07 points (LLM) and 0.21 points (kNN at k = 10, rescored or rerun without the flagged
photos as neighbours), against dropping as many photos with the same gold classes. The flagged photos on their own,
against unflagged photos with the same gold classes, in level-1 macro F1 points with 95% bootstrap intervals (LLM;
flagged photos per sample in brackets). The code and every comparison are in
[`meta/audits/location_flags_eval/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/main/meta/audits/location_flags_eval):

| flag | EUNIS Gemma | EUNIS LFM | WorldCover Gemma | WorldCover LFM |
|---|---:|---:|---:|---:|
| `bad_location` | −4.0 [−18.1, 6.6] (52) | −4.4 [−17.5, 5.5] (52) | −11.6 [−20.5, −4.6] (399) | −10.0 [−18.9, −3.8] (399) |
| `coarse_location` | −5.0 [−10.4, 0.3] (422) | −0.7 [−5.7, 4.2] (422) | −9.1 [−16.9, −2.2] (370) | −9.4 [−17.0, −3.1] (370) |
| `stacked_location` | −1.8 [−3.5, −0.0] (9,717) | −1.3 [−2.9, 0.3] (9,717) | −1.9 [−6.1, 0.5] (3,700) | −2.5 [−6.6, −0.1] (3,700) |
| `at_sea` | +4.4 [−0.4, 9.1] (242) | +0.9 [−2.5, 3.0] (242) | −0.8 [−4.4, 2.9] (192) | +0.1 [−3.1, 3.1] (192) |
| `aircraft_view` | −5.3 [−11.4, 0.7] (215) | +2.2 [−5.6, 8.5] (215) | −9.2 [−14.9, −2.4] (442) | −7.8 [−14.6, −2.3] (442) |
| `not_photo` | −1.8 [−10.1, 5.3] (209) | −3.7 [−11.2, 3.1] (209) | −2.2 [−13.6, 6.4] (208) | −6.3 [−15.4, 1.2] (208) |
| `bad_timestamp` | +0.2 [−10.5, 9.2] (112) | −1.9 [−10.8, 7.0] (112) | −1.8 [−11.8, 5.9] (226) | −1.2 [−11.5, 7.2] (226) |

*Table: one row per flag and one column per eval and captioner; level-1 macro F1 of the flagged photos minus that of unflagged photos with the same gold classes, in points, with its 95% bootstrap interval in brackets, then the flagged photos per sample in parentheses.*

## Maps

Four maps per platform, from its stored photos: photos per H3 cell (resolution 4), and the first three principal
components of each cell's mean SigLIP2 image embedding, mean Gemma caption embedding and mean LFM caption embedding,
drawn as red, green and blue. Cells with similar colours hold similar photos or captions; a colour has no fixed
meaning. Cells with fewer than 100 photos are drawn fainter and count less in the components.

![Photos, PCA of their SigLIP2 embeddings, Mapillary](assets/photos_pca_mapillary.png)

*Figure: Mapillary photos, the first three principal components of the mean SigLIP2 image embedding per H3 cell (resolution 4), drawn as red, green and blue.*

Every map, per platform:

| platform | photos per cell | photos, PCA | Gemma captions, PCA | LFM captions, PCA |
|---|---|---|---|---|
| Flickr | [map](assets/photos_counts_flickr.png) | [map](assets/photos_pca_flickr.png) | [map](assets/captions_gemma4_pca_flickr.png) | [map](assets/captions_lfm3_vl_pca_flickr.png) |
| Mapillary | [map](assets/photos_counts_mapillary.png) | [map](assets/photos_pca_mapillary.png) | [map](assets/captions_gemma4_pca_mapillary.png) | [map](assets/captions_lfm3_vl_pca_mapillary.png) |
| Wikimedia | [map](assets/photos_counts_wikimedia.png) | [map](assets/photos_pca_wikimedia.png) | [map](assets/captions_gemma4_pca_wikimedia.png) | [map](assets/captions_lfm3_vl_pca_wikimedia.png) |
| iNaturalist | [map](assets/photos_counts_inaturalist.png) | [map](assets/photos_pca_inaturalist.png) | [map](assets/captions_gemma4_pca_inaturalist.png) | [map](assets/captions_lfm3_vl_pca_inaturalist.png) |
| WildObs | [map](assets/photos_counts_wildobs.png) | [map](assets/photos_pca_wildobs.png) | [map](assets/captions_gemma4_pca_wildobs.png) | [map](assets/captions_lfm3_vl_pca_wildobs.png) |
| Wildlife Insights | [map](assets/photos_counts_wildlife_insights.png) | [map](assets/photos_pca_wildlife_insights.png) | [map](assets/captions_gemma4_pca_wildlife_insights.png) | [map](assets/captions_lfm3_vl_pca_wildlife_insights.png) |
| iWildCam | [map](assets/photos_counts_iwildcam.png) | [map](assets/photos_pca_iwildcam.png) | [map](assets/captions_gemma4_pca_iwildcam.png) | [map](assets/captions_lfm3_vl_pca_iwildcam.png) |
| Snapshot USA | [map](assets/photos_counts_snapshotusa.png) | [map](assets/photos_pca_snapshotusa.png) | [map](assets/captions_gemma4_pca_snapshotusa.png) | [map](assets/captions_lfm3_vl_pca_snapshotusa.png) |

*Table: one row per platform, a link to each of its four maps.*

The [Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) draws the same components
for any region.

## Columns

The columns of the configs:

| column | meaning |
|---|---|
| `platform`, `photo_id` | the photo on its platform; joins every config |
| `image` | the photo (Hugging Face `Image`); empty when its license does not allow sharing it |
| `lat`, `lon`, `country`, `continent` | as in the source table |
| `captured_at` | when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and Flickr the camera's local time (its `Z` is not a real time zone) |
| `license` | the license of the photo |
| `url`, `fetch_url` | link in the source table, link downloaded |
| `status` | `ok`, or why there is no photo (`http_404`, ...) |
| `bytes` | size of the image |
| `scene_id`, `cluster_id` | scene and cluster in the GeoReSeT corpus, when known |
| `origin` | where the row came from: `raw`, `cluster_sample` or `inaturalist` |
| `caption`, `finish_reason`, `n_new_tokens` | captions: the paragraph, why it stopped, its length in tokens |
| `vector` | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers |
| `score_landscape` | `scores`: the landscape score |
| `shard` | `index`, `flags`: the file that holds the photo |
| `width`, `height`, `edge_score`, `is_360` | `flags`: image size, how well its edges join (2:1 photos only), 360° panorama |
| `bad_location`, `coarse_location`, `stacked_location`, `at_sea`, `aircraft_view`, `not_photo`, `bad_timestamp` | `flags`: location artifacts |
| `sea_km`, `pile` | `flags`: distance to the coast in km (0 on land), photos of the platform on the same point |
| `caption_similarity` | `flags`: cosine of the photo's two caption embeddings |

*Table: one row per column or group of columns, with what it holds.*

## Considerations for using the data

- **Personal information.** Some photos show people, faces or licence plates, as the platforms published them;
  nothing is blurred. Do not use the photos to identify or profile individuals.
- **Uneven coverage.** Photos follow where people take and share them: roads for Mapillary, sights for Flickr and
  Wikimedia, wildlife sites for the camera traps, and a landscape subset for iNaturalist. The cap per H3 cell thins
  the densest places but cannot fill the empty ones.
- **Flagged, not removed.** Wrong coordinates and dates, 360° panoramas and non-photographs are flagged in `flags`
  and kept everywhere else (see [Flags](#flags)). The flags miss some: `not_photo` marks 17,989 photos, while about
  74,618 captions do not call the image a photograph.
- **Machine captions.** Both captions are written by models and nobody checked them; they can be wrong or invent
  details.

## Licenses and limits

Every photo keeps its own license, in `license`. Reuse a photo under its license and credit its author.

- **Images kept private.** The {private_images} stored photos whose license does not allow sharing them ("All Rights
  Reserved", "Do not reuse" or none, nearly all from Flickr) keep their row, embedding, captions, scores and flags
  here, but their `image` is empty: the images stay in a private dataset, for research only, and `url` links to the
  source.
- **NonCommercial and NoDerivatives.** {nc_photos} photos are under a NonCommercial (NC) Creative Commons license and
  {nd_photos} under a NoDerivatives (ND) one. They may not be used for commercial purposes (NC), or shared once
  changed (ND). Check that your use, model training included, fits these terms.
- Links rot: a stored photo stays here, a missing one may be gone at the source. Signed Mapillary links have expired.
- **Takedown.** To have a photo or its data removed, open a discussion on this repository.

<details>
<summary>Most common licenses</summary>

The licenses of the most stored photos:

{license_table}

*Table: one row per license, the most common first, with its number of stored photos; n/a where the source gives none.*

</details>

Code: {code}

## Changelog

Each Hub tag and the latest [code release](https://github.com/NoeFlandre/GeoReSeT/releases) when it was written:

| Hub tag | Date | Change | Latest code release |
|---|---|---|---|
| v4.0 | 2026-12-11 | One naming with the other GeoReSeT datasets ([#273](https://github.com/NoeFlandre/GeoReSeT/issues/273)): the vector column is `vector`, caption folders and configs use the model aliases (`gemma4`, `lfm3_vl`), the vector and score files name their model, revision and code commit in their footer, a root `CITATION.cff`; the photo data are unchanged. Card: caption settings, a license table, the seven authors, and the iNaturalist flags counted without orphan rows (2,187,097) | v1.0.0 |
| v3.1 | 2026-12-10 | A "Considerations for using the data" section, how the iNaturalist subset was preselected, and the location-flag evaluation names the frozen audit lists it was scored on | v1.0.0 |
| v3.0 | 2026-12-10 | iNaturalist reads like the other platforms: `index`, `embeddings` and `scores` keep only the photos of the landscape subset, and the iNaturalist embeddings and scores use the shard packs | v1.0.0 |
| v2.2 | 2026-12-10 | A STAC Collection of the stored photos' area and dates, `stac/collection.json` | v1.0.0 |
| v2.1 | 2026-12-10 | An intro and a caption for every table and figure, a takedown contact and this changelog | v1.0.0 |
| v2.0 | 2026-12-08 | Images whose license does not allow sharing them are private: their row, embedding, captions, scores and flags stay here, their `image` is empty | v1.0.0 |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

## Citation

```bibtex
@misc{{flandre2026georesetphotos,
  author       = {{Flandre, No{{\'e}} Y. and Aniraj, Ananthu and Marcos, Diego and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain}},
  title        = {{GeoReSeT geotagged photos}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\url{{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos}}}}
}}
```
