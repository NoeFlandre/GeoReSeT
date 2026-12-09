# Evaluation with Qwen3.5-9B

The model reads one text, a corpus sentence or a photo caption, and names the land classes of the place it
describes. Two maps give the truth: the EUNIS habitat map, whose finest-level answers roll up to coarser levels,
and ESA WorldCover 2021 (one level). Everything runs on Grid'5000; checks run there too (`scripts/g5k/check.sh`).

The pipeline below is written for the EUNIS corpus pools. The other pools differ only in how the pool is built:

| Pool | Built by | Truth |
|---|---|---|
| EUNIS, corpus sentences (`yes`, `no`) | `prepare` | the EUNIS shares of the sentence's polygon, every class at 0.1 or more |
| EUNIS, translated and matched English | `prepare-translated` | the same |
| WorldCover, corpus sentences | `prepare-worldcover` | the WorldCover shares of the polygon, every class at 0.1 or more, read through a VRT on ESA's public bucket |
| EUNIS, photo captions | `prepare-photos`, then `photo-root` per captioner | the EUNIS pixel under the photo |
| WorldCover, photo captions | `prepare-photos-worldcover`, then `photo-root` | the WorldCover pixel under the photo |

The corpus publishes the polygons' labels of both maps, one row per polygon, for anyone to use:
`polygons/eunis/` and `polygons/worldcover/`. `georeset-assess label-corpus-worldcover` writes the
WorldCover ones with the same code and VRT as the WorldCover pools (`worldcover.label_corpus`), in the layout
of the EUNIS ones (`labelling.label_table`), and `publish-corpus-worldcover` pushes them in one commit.

## Pipeline

1. **Pool** (`georeset-assess prepare --round <round> --landuse yes|no`): English
   sentences (`translation = original`) that the labelling round marks `yes`
   (or `no`), linked to exactly one polygon with an EUNIS label
   (`polygons/eunis/`). Rounds: `lfm25-dspark-p2fb4856` (the default) and
   `gemma4-e4b-p2fb4856`. Source: `NoeFlandre/GeoReSeT-Corpus` at `2d89d7c`
   (v2.2). Gold codes are the classes whose share is at least 0.1. Each sentence
   gets its H3 cell at resolution 5, from its coordinates.
2. **Order** (`round_robin`): seeded round-robin across H3 cells. Every round
   takes one sentence per cell that still has sentences, so any prefix stays
   balanced. The run keeps the first 100,000 positions.
3. **Answer** (`georeset-assess work`): vLLM, greedy, repetition penalty 1.1, the chat
   template's thinking mode off, up to 4,096 new tokens. Prompt `zero-shot-v2`:
   the habitats of the area around the place, one line per class with its full
   EUNIS path, the unnamed map classes described, `NODATA` left out. The answer
   is the last `FINAL:` after any `</think>`.
4. **Score** (`georeset-assess finalize`): micro and macro F1 at levels 1, 2 and 3 on
   the first 1,000, 10,000 and 100,000 positions, against an always-most-frequent
   baseline. A parent class is positive when any of its children is positive.
   Every F1, the model's and the baseline's, here and in the nearest-neighbour,
   per-place and per-language tables, has its 95% percentile bootstrap interval
   in `<column>_low` and `<column>_high` (1,000 resamples of the texts with
   replacement, fixed seed); the cards print it in brackets after the score.
   The record in `summary.json` names the model and its revision. The same step
   slices the answers, with no new run, into `breakdown/by_source.parquet` (micro
   and macro F1, each with its 95% percentile bootstrap interval over 1,000
   resamples of the slice's texts at a fixed seed, and the number of texts per
   source, at every level, for the model and the nearest neighbours at every k) and
   `breakdown/gold_labels.parquet` (how often each class is the truth, at every
   level, in the model's sample and the neighbours' test set, over all texts and
   per source). A sentence's source is its corpus source (`wikipedia`,
   `website`, `wikivoyage`, `osm_description`), looked up once in the corpus and
   kept in the root's `sources.parquet`; a photo's is its platform. A sentence can
   hold several gold classes: each one is counted once per sentence that holds it.
5. **Publish** (`georeset-assess publish`): one Hub folder per pool, named after the
   pool and the model that labelled it (`eunis/sentences/yes/lfm/`, `eunis/sentences/no/lfm/`,
   `eunis/sentences/yes/gemma/`; photo and WorldCover runs name their own folder). Each
   folder has `predictions.parquet` (one row per sentence), `metrics.parquet`,
   `summary.json`, the maps, the experiments that ran and the card.
   `georeset-assess publish-comparison --root <lfm-yes> --root <lfm-no> [--root <other-yes>] [--tag vX.Y]`
   adds the root README, the side-by-side comparison and its dataset configs (one per
   kind of table, such as `predictions` or `knn-metrics`, listing that file of every
   folder), in the same commit, removes files of earlier layouts, and tags the commit
   when `--tag` is given. Every folder table goes up with its inputs as its first
   columns (`configs.TAGS`: eval, texts, source dataset and revision, labelling round
   or captioner, language model and revision), read from the folder's `summary.json`.
   `georeset-assess refresh-card [--pending "<run still to come>" ...]` rebuilds the
   root card from the pools already on the Hub, reading only their small files
   (summaries, metrics, nearest-neighbour scores, per-source and gold tables), and
   adds a "Scores by source" and a "Gold classes" table per eval for the pools
   that have them. Each source row gives its scores with their intervals, marks a
   slice of fewer than 100 texts, and lists the source's most frequent gold classes. Sections and dataset configs that
   other runs added, such as the text quality audit, are kept as they are. The
   commit is refused if the card changed while it was being rebuilt.
   `georeset-assess landscape --snapshot <dir> --scores <dir>` slices the four
   photo pools by each photo's SigLIP2 landscape score (`scores/` of the photo
   dataset, `google/siglip2-base-patch16-224`, read at
   `settings.PHOTO_SCORES_REVISION`). Each pool's sample is ranked by score and cut
   into thirds and tenths of equal size; each part is scored like a source slice
   (micro and macro F1 with 95% intervals, model and neighbours at every k), beside a
   `majority` baseline that gives every photo of a part its most frequent true class
   (level 1), into `landscape/metrics.parquet`. The class mix of each part, not
   reweighted, goes to `landscape/gold_labels.parquet`, and the model's precision,
   recall and F1 on each true class of each part to `landscape/classes.parquet`, so a
   class can be followed across the parts with the mix held out. The command draws
   `assets/landscape.png` (micro and macro F1 per tenth, with the baseline) and
   `assets/landscape_classes.png` (F1 of each frequent class per tenth), picks three
   open-licensed photos of each tenth from a few whole shards of the photo dataset
   (`assets/landscape_examples.jpg`, credited in `assets/landscape_examples.csv`),
   and commits it all at once, refused if the dataset moved meanwhile. It runs on
   any machine with a few GB of memory: one download of the scores (about 1.3 GB),
   of six photo shards and of the photo answers. Then `refresh-card` folds the
   charts, the examples and a computed conclusion under "More results" on the root
   card, and adds a "Landscape score" section (each third's scores and class mix) to
   each photo pool's card.
   `georeset-assess shared --snapshot <dir>` scores each LFM and Gemma sentence
   pool of an eval and kind (`yes`, `no`, translated, matched) again on the
   sentences both samples hold: each round's pool gives it its own sample, so
   only about two thirds to three quarters of the sentences are in both. The
   published scores stay on the whole samples; each folder gets
   `shared/metrics.parquet` (as `by_source.parquet`, for the shared sentences, model
   and neighbours at every k), in one commit. `refresh-card` then adds a folded
   table to the root card and a section to each folder card.
6. **Maps** (`georeset-assess redraw-maps --snapshot <dir> [--shapes <folder>=<root> ...]`):
   every map of every folder is drawn by one function (`worldmap.plot`), in one
   design: a dark plate carrée frame with the 2:1 shape of the world, the title
   above and the key below, so all images have the same size. Shapes that cross
   the antimeridian are drawn on both sides of it. This command downloads the
   published predictions, summaries and KNN regions once, redraws every
   `assets/*.png` and uploads them in one commit, leaving the cards untouched.
   The places map of a folder needs the `shapes.parquet` of its run root.
## Noise-filter audit

Would dropping some corpus sentences make the evaluation say more about the land? Nine
candidate filters (`filters.FILTERS`) each flag sentences; nothing is removed from the
corpus and the audit chooses no filter. Flags are computed for every English sentence
tied to one polygon, from one download of the corpus at the pinned revision and of both
labelling rounds' decisions (`filters.corpus_flags`, about a minute and 7 GB of memory).

| Filter | Flags |
|---|---|
| `repeated` | a text that appears 10 times or more in the English corpus (case and outer spaces ignored) |
| `short` | fewer than 4 words |
| `boilerplate` | website interface text (read more, skip to, cookies, sign in, add to cart, …) |
| `marketing` | first or second person (we, our, us, you, your) |
| `listing` | phone, e-mail, web address, price, opening hours |
| `reference` | citations, reference entries, Wikipedia edit marks, coordinates |
| `coarse_place` | a polygon tagged `boundary=*` or `place=*` |
| `disagreement` | the LFM and Gemma rounds do not give the same decision |
| `indoor_terms` | indoor words (room, kitchen, menu, interior, nave, altar, …) |

Every arm of a comparison is a subset of the same scored sample, so the model, prompt,
seed and answers are the same (`ablation`). A filter is compared with the unfiltered
sample and with two kinds of control that drop as many sentences: at random, and in the
same number per stratum, a sentence's source and level-1 gold classes (*matched*), so the
mix stays the filter's. The **effect** is the filter's F1 minus the mean F1 of its matched
controls; the **change** is its F1 minus the unfiltered F1. Each gets a 95% paired
bootstrap interval (1,000 resamples; each resample goes to the arms it compares, and to a
different control draw), and the effect a two-sided p-value from the same resamples,
corrected over the filters with Holm's method. See [ADR 0005](adr/0005-filters-flag-and-are-compared-with-matched-controls.md).

1. **Rescoring** (`georeset-assess ablate-filters --snapshot <dir>`, any machine with
   16 GB): the published answers of the eight sentence pools (EUNIS and WorldCover, `yes`
   and `no`, LFM and Gemma), the LLM's and the nearest neighbours' at the pool's best k,
   scored without each filter's sentences, 1,000 control draws of each kind. Writes
   `<pool>/filters/rescored.parquet`, `removed.parquet` (flagged per source) and
   `examples.parquet` (50 flagged sentences per filter and source), in one commit.
2. **Search again** (`knn.sh ablate-knn --pool <folder>`, one GPU job per run root):
   rescoring only takes flagged sentences out of the test side. This searches the
   neighbours again with each filter's sentences out of the pool: per sentence, on the
   test sentences that no filter flags, and per place, on the test places that keep a
   sentence in every arm. Each arm is a search, so 10 control draws of each kind. The job
   rebuilds the root's vectors in node storage as the nearest-neighbour job does, names
   the pool folder (early roots record folder names of an earlier layout), and commits
   `<pool>/filters/rerun.parquet`.
3. **Card** (`georeset-assess ablation-card --snapshot <dir>`): the "Noise filters"
   section of the root card (level-1 macro F1 of the LFM `yes` pools, then every significant
   effect of the eight pools) and one dataset
   config per eval and table, in one commit. `refresh-card` keeps both.

```bash
GR_ROOT=<root> POOL=<pool.parquet, if not in the root> oarsub -q abaca -l gpu=1,walltime=6:00 -n gr-ablate-knn \
  -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
  "bash <code>/scripts/g5k/knn.sh ablate-knn --pool eunis/sentences/yes/lfm"
```

**Results** (December 2026, all eight pools; numbers on the
[card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment#noise-filters)).
On level-1 macro F1, against matched controls, after Holm:

- Most raw changes are explained by the size and mix of the drop: the effect is far
  smaller than the change, and the LLM label already removes most flagged text (the
  cheap flags hit far fewer sentences in the `yes` pools).
- `short` helps in every `no` pool scored by the LLM (+0.3 to +0.6 points) and in the
  nearest neighbours' answers on two of them; never significant in `yes` pools.
- `coarse_place` helps the LLM on the EUNIS `yes` pools (+0.3) but hurts the nearest
  neighbours' answers on the EUNIS `no` pools (−1.3 to −1.4).
- `disagreement` hurts in three `no` pools (−0.6 to −1.6 for the LLM): sentences the two
  rounds disagree on are easier than their stratum, not noise.
- `repeated` helps once (WorldCover `no` Gemma, +0.6). `marketing` hurts slightly in the
  WorldCover `no` pools. `boilerplate`, `listing`, `reference` and `indoor_terms` show no
  effect worth a tenth of a point.
- Searching the neighbours again changes none of this: with 10 control draws per arm, no
  rerun effect on level-1 macro F1 is significant.

## Land-use comparison

The same run on the two pools of the default round, and on the yes pool of the
Gemma round, to see whether the labelling changes the downstream scores. Only
the pool differs: the source, model, prompt, sample size and seed are identical.
Each run has its own root on the home compute site: one for LFM yes, one for LFM
no and one for Gemma yes. Each root keeps its own order, queue, results and
final. The code and the model live once in the first root; the other roots link
to them.

The LFM no pool was published without nearest-neighbour results, so the root
README gives it the model experiment only and leaves experiments 2 and 3 out.

Unparsable or truncated answers count as empty predictions, and the reason is
recorded.

## Labelling rounds: the yes pool of each round

Each round picks its own yes pool, with the same rules, seed and sample size, so
only the labeller differs. Gemma's 4,652,060 failed rows (mostly unclosed
thinking) are not in its pool.

| | LFM (`lfm25-dspark-p2fb4856`) | Gemma (`gemma4-e4b-p2fb4856`) |
|---|---|---|
| Yes sentences in the round | 31,942,259 | 34,681,125 |
| Sentences in the pool | 2,031,536 | 2,228,299 |
| Sample | 100,000 | 100,000 |
| Truncated answers in the sample | not recorded | 324 |

Model scores on the 100,000 sample (micro / macro F1):

| Level | LFM yes | Gemma yes | LFM baseline | Gemma baseline |
|---|---|---|---|---|
| 1 | 0.354 / 0.207 | 0.351 / 0.206 | 0.320 / 0.041 | 0.318 / 0.041 |
| 3 | 0.201 / 0.015 | 0.194 / 0.015 | 0.304 / 0.003 | 0.302 / 0.003 |

The two rounds score within 0.01 of each other at both levels.

The LFM pool was rebuilt at v2.2 and is identical to the v2.1 pool it was scored
on: same ids, polygons and gold codes.
## Pinned inputs

All in `settings.py`: source dataset revision `2d89d7c` (v2.2), model
`Qwen/Qwen3.5-9B` at `c202236` (bfloat16), `vllm==0.34.0` (locked in `uv.lock`,
extra `gpu`), seed 42.

Prompt and model were chosen on the first 1,000 sentences. Micro F1 at level
3: LFM3-1.7B with prompt v1 0.097, with v2 0.160; Qwen3.5-9B with v2 0.159,
but 0.352 at level 1 against 0.220. Gemma 4 26B-A4B with v2 scored close to
Qwen (0.331 at level 1) and needs 80 GB GPUs.
## Nearest-neighbour test

A second test of the corpus, with no language model. Each sentence's H3 cell
has a resolution-2 parent (about 87,000 km²); a seeded 20% of those parents
are test regions. Test sentences are the 100,000 LLM-eval sentences inside
test regions; neighbours are every pool sentence outside them, minus any
sentence whose text also appears in test. Vectors are the corpus's own
`harrier-oss-v1-0.6b` embeddings, so nothing is embedded again. A test
sentence takes every class held by at least half of its k nearest neighbours
(cosine), or the most held class, for k in 1, 5, 10, 25 and 50; scoring is the
same as for the LLM.

```bash
# Home site, one job after the other, each appending to the default root
bash <code>/scripts/g5k/run.sh knn-vectors
# GPU job: embed the pool texts the corpus has no vector for (a no-op when none)
bash <code>/scripts/g5k/run.sh knn-embed --model-dir <harrier>
bash <code>/scripts/g5k/run.sh knn
```

`knn` refuses to run while any test sentence has no vector, so a skipped
`knn-embed` cannot shrink the test set unnoticed.

## Nearest neighbours per place

Experiment 3 repeats the same split and vote per place: a place is one polygon,
its vector the re-normalised mean of all its sentences' vectors. Test places are
the polygons of experiment 2's test sentences, rebuilt from every pool sentence
they have in the test regions; neighbour places come from the other regions,
and a test polygon is never a neighbour. Scores are given for all places and by
sentences per place (1, 2–4, 5–19, 20+), for every k.

```bash
bash <code>/scripts/g5k/run.sh knn-places
```

`finalize` and `publish` (also through `run.sh`) add a section, the files and,
for experiment 2, the split map, for each of `<root>/knn` and
`<root>/knn_places` that exists.

## Location only

Do the nearest neighbours read the text, or the place? Similar texts often come
from nearby places, which share their land. This baseline (`location`) repeats
experiments 2 and 3 with the text never read: a text's vector is its point on
the unit sphere, at the centre of its H3 resolution-5 cell (about 9 km across:
every pool keeps the cell, not always the coordinates), so its nearest
neighbours are the training texts closest on the map (great-circle distance; a
k-d tree, exact, on the CPU). Texts of one cell share a point, and the search
breaks their ties in a fixed order. Everything else is the text test's: the same test texts, training pool
and held-out regions, so the closest neighbours lie outside the test text's
region too, the same copy rule, vote, k values and scores. Each row keeps its
own point, even when another row elsewhere has the same text. The photo pools
kept on Grid'5000 hold places but no captions, so for photos no training photo
is dropped as a copy of a test caption. A place's point is the mean
of its texts' points, normalised again.

1. **Search** (`knn_geo.sh --pool <folder>`, one CPU job per run root, minutes):
   stages the root's order, legend and pool in node storage (`POOL` as for
   `knn.sh`), runs `knn-geo`, and commits `<folder>/knn_geo/` (and, for
   sentence pools, `<folder>/knn_places_geo/`): predictions, metrics and a
   summary with the median distance to the closest training text. Nothing comes
   back to the home but the logs.
2. **Card** (`georeset-assess location-card --snapshot <dir>`, any machine): reads
   the text and location answers of every pool, writes `gap.parquet` beside each
   (per level and metric: each method at its own best k, text minus location,
   with a 95% paired bootstrap interval over the same test texts), and adds the
   "Location only" section and a `location-<eval>-gap` config to the root card,
   in one commit.

```bash
GR_ROOT=<root> POOL=<pool.parquet, if not in the root> oarsub -q abaca \
  -p "gpu_count=0 AND memnode>=65536" -l nodes=1,walltime=1:00 -n gr-knn-geo \
  -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
  "bash <code>/scripts/g5k/knn_geo.sh --pool eunis/sentences/yes/lfm"
```
## Translated sentences

Every run above reads sentences written in English (`translation = original`). The
translated runs read the others: sentences the corpus machine-translated into English
with NLLB-200 3.3B (`translation = nllb`), whose English (`text_en`) becomes the
sentence the model reads. The original sentence and its NLLB source language are kept
as `source_text` and `language`. Everything else is the run's usual pipeline: the yes
pool of a labelling round, one polygon, the gold, the sampler (seed 42, 100,000
sentences), the model, the prompt, both nearest-neighbour experiments and the scores.

Translated sentences come from other places than English ones. Each translated run
therefore has a matched run: English sentences of the same pool rules from the H3
cells of the translated sample, in the same round-robin order (`matched_order`). Both
are scored per source language too, for the eight most common languages
(`languages.parquet`, and `knn/languages.parquet` for the neighbours).

| Folder | Sentences | Map |
|---|---|---|
| `eunis/sentences/translated/{lfm,gemma}` | translated | EUNIS |
| `eunis/sentences/matched/{lfm,gemma}` | English, same cells | EUNIS |
| `worldcover/sentences/translated/{lfm,gemma}` | translated | WorldCover |
| `worldcover/sentences/matched/{lfm,gemma}` | English, same cells | WorldCover |

Neighbour vectors come from the corpus: `embeddings_en/` (keyed by the SHA-256 of
`text_en`) for translated sentences, `embeddings/` for English ones; the texts without
one (Gemma's yes sentences that LFM did not mark) are embedded in the job with the
same model. A translated EUNIS pool holds about 15 million sentences, so its
neighbours run in node-local storage on a large GPU (`scripts/g5k/knn.sh`), and the
search scores the keys a slice at a time.

```bash
# A whole abaca CPU node with a few hundred GB of memory: one local copy of the
# corpus (snapshot of data/, labels/<round>/decisions.parquet and polygons/), then
# both roots of one round and task
georeset-assess prepare-translated --source <copy> --round <round> --task eunis \
  --translated <node>/tr-eu-tr-lfm --matched <node>/tr-eu-en-lfm
# The EUNIS pools (several GB) are kept off the homes, for example on another
# site's home; each root's order, legend and record go to every site, with
# code -> ../<code>, env and model -> ../gr-eval/*, and a HOLD file at home so the
# controller scores but does not publish
GR_ROOT=<root> bash <root>/code/scripts/g5k/controller.sh
GR_ROOT=<root> POOL=<host>:<pool.parquet> bash <root>/code/scripts/g5k/knn.sh
# Once both are in: score and publish each root (one commit each), then the card
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh finalize
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh publish
georeset-assess card-translated --root <root> [--root <root> ...] --snapshot <dir> \
  --english eunis/sentences/yes/lfm --english eunis/sentences/yes/gemma \
  --english worldcover/sentences/yes/lfm --english worldcover/sentences/yes/gemma
```

Workers are named after their run (`gr-w-<cluster>.<root>`), so the controllers of
runs going on at the same time each see and cancel only their own.

## E0: text on top of AlphaEarth

Does the corpus text add to AlphaEarth Foundations satellite embeddings for predicting
the EUNIS level-1 habitats of OSM places in Europe? (issue #134; code in
`alphaearth/`.) The first step picks the places (`alphaearth.places`):

```bash
# One download of the corpus (data/, polygons/shapes/, polygons/eunis/ and both rounds'
# decisions); writes places.parquet and places.json (inputs, counts per rule, splits)
georeset-assess aef-places --root <root> [--revision <corpus commit>] [--size 150000]
```

A place is a polygon with a level-1 EUNIS gold (classes at 0.1 of the polygon or more,
`NODATA` left out), at least one relevant English sentence (`original` or `nllb`,
either round `yes`) from a document of that polygon only, and an area of 100 km² or
less; 150,000 of them are kept by the seeded round-robin over H3 resolution-5 cells
(seed 42). Each seed (42, 43, 44) splits them by resolution-2 parent: the Assessment's
test area (20% of the parents), then 10% of the rest for validation, the rest for
training. The command prints how many polygons each rule leaves, and the places of
each split per seed.

The second step reads one AlphaEarth vector per place from the 2021 annual layer
(`alphaearth.aef`), over HTTPS from the Source Cooperative mirror of the AEF COGs (no
credentials; `--source` takes another URL or a local copy laid out the same way):

```bash
# Needs the labelling extra (rasterio, shapely). Downloads aef_index.parquet into <root>
# once, the corpus' polygons/shapes/ at the revision of places.json, then reads zone by zone
georeset-assess aef-sample --root <root> [--source <AEF annual URL or folder>] [--workers 16]
```

Each place takes the pixels whose centres lie inside its polygon (the pixel under its
centroid when none does, `method = centroid`; a seeded sample of 10,000 when more do,
`method = sampled`), dequantised as `(v / 127.5) ** 2 * sign(v)` with `-128` as NoData.
The pixels' unit vectors are summed and the sum re-normalised; `coherence` is the length
of their mean. A polygon over two UTM zones takes each zone's pixels from that zone's
tiles. Places with more than half their pixels NoData are dropped. Each zone is written
as `aef_2021/part-<zone>.parquet` (`polygon_id, aef, n_pixels, method, coherence,
nodata_share`) with its counts in `part-<zone>.json`; a rerun skips the zones written.
With `GEORESET_TRACKIO` set, each zone logs `places_done`, `places_per_s`,
`centroid_share` and `nodata_share` to the Trackio project `GeoReSeT-AlphaEarth`.
The third step builds one English text vector per place, for each definition of a
relevant sentence (`alphaearth.text`): `lfm25` (LFM2.5 `yes`), `gemma4` (Gemma `yes`),
`both` (both `yes`) and `either` (either `yes`):

```bash
# One download of the sentences and decisions, one of the stored vectors; reads the
# places of aef-places; writes text_<definition>.parquet and text.json
georeset-assess aef-text --root <root> [--revision <corpus commit>] \
  [--vectors-revision <corpus revision with embeddings/>] [--definition lfm25 ...] \
  [--model-dir <local copy of microsoft/harrier-oss-v1-0.6b>]
```

A place's sentences are its relevant English sentences from documents of that polygon
only; NLLB translations with any `translation_flags` are left out, and an English text
repeated in a place counts once. Each takes the corpus' Harrier vector of its English
text (`embeddings/` by `text_sha256` for `original`, `embeddings_en/` by
`text_en_sha256` for `nllb`; the same text's vector from the other folder when its own
has none). The place vector is the mean of these, re-normalised (1024 float32), beside
`n_sentences`, `n_original` and `n_translated`. A place with no sentence under a
definition is left out of that definition's table. The stored vectors are read at
`--vectors-revision` (default the Assessment's `EMBEDDINGS_REVISION`), since the
default corpus revision has no `embeddings/` folder.

A text with no stored vector at all (Gemma-only `yes` sentences, until
NoeFlandre/GeoReSeT-Corpus#130) stops the command before anything is written. With
`--model-dir`, on a GPU, those texts are embedded with the Assessment's `embedding`
settings (same model, instruction and token limit, bf16, L2-normalised) after its
canary has found stored vectors again; `text.json` records how many. The command prints
the texts and those with no stored vector, then per definition the places, sentences,
translated share and places per bin of sentences (1, 2–4, 5–19, 20+).

The fourth step fits and scores the probes (`alphaearth.features`, `alphaearth.probe`), from
`places.parquet`, the AlphaEarth vectors (`aef_2021/part-*.parquet`) and the text vectors of each
relevance definition (`text_<definition>.parquet`) in the root:

```bash
# Every run of the grid by default; repeat an option to choose (a canary: one seed, 1k places)
georeset-assess aef-probe --root <root> [--features aef ...] [--definition lfm25 ...] \
    [--classifier linear|mlp ...] [--seed 42 ...] [--size 1k|10k|full ...] [--epochs 30]
```

A run is a feature set (`loc`: spherical harmonics of the place up to degree 10; `aef`; `text`;
`text64`: the text's first 64 principal components; `tag`: the 100 most frequent OSM tags, one-hot;
and the combinations `aef+text`, `aef+text64`, `aef+loc`, `aef+tag`), a relevance definition, a
classifier (one-vs-rest logistic regression, or an MLP of one hidden layer of 256), a split seed and a
train size. Each block of features is z-scored on the training places and divided by the square root
of its width. The grid point, the decision threshold and the MLP's epoch are chosen on the validation
macro F1; the test places are scored once, macro F1 (the headline) and micro F1 with 95% bootstrap
intervals, beside the most frequent class of train. It writes `metrics.parquet` (one row per run),
`gap.parquet` (what text, tags and location add to `aef`, with paired bootstrap intervals),
`predictions.parquet` (the test places of every run) and `summary.json`. With `GEORESET_TRACKIO` set,
each run is a Trackio run of the project `GeoReSeT-AlphaEarth`.
