# How it's built

```
# Photos
manifest              every photo with a public https link                        -> manifest.parquet (local)
landscape             the iNaturalist landscape subset, as manifest rows (source inaturalist)
fetch                 download per source, shards of about 40 MB of images        -> data/<source>/shard-NNNNN.parquet
mapillary-fetch       the mapillary:// rows through the Graph API, capped          -> data/mapillary/shard-NNNNN.parquet
cap                   the photos above the cap of 1,000 per H3 cell, seeded (no change on the Hub)
rewrite-cap           remove those photos from the shards, the index and the flags
harmonise             one-off: the v4.0 naming of the published tables (GeoReSeT#273); photo data unchanged
clean-columns         one-off: the v4.0 photo columns of data/ and index/, into a pull request (GeoReSeT#311)
index                 status of every photo of the source table                   -> index/part-NNNNN.parquet
shape                 360° check of the stored images (is_360)                    -> flags/<source>/shards-AAAAA-BBBBB.parquet
location              location artifacts from the index and captions (bad, coarse, -> the same flags table
                      stacked, at sea, aircraft view, not a photo, bad timestamp)

# Image embeddings and landscape score
embed                 SigLIP2 embedding of each stored photo                      -> embeddings/<source>/shard-NNNNN.parquet
landscape-embeddings  the stored iNaturalist photos' embeddings, copied        -> embeddings/inaturalist/shards-AAAAA-BBBBB.parquet
landscape-score       landscape score of each embedded photo (one prompt)         -> scores/<source>/shard-NNNNN.parquet
landscape-mosaic      three thresholds per source, one mosaic each                -> assets/scores_landscape_<source>.jpg

# Captions, by Gemma 4 E4B-it and LFM3-VL-2B
dispatch              caption workers on Grid'5000 GPUs until every shard is done -> captions/<model>/<source>/shard-NNNNN.parquet
caption               one caption worker (run by dispatch, one GPU)
caption-embed         Harrier embedding of each caption                           -> caption_embeddings/<model>/<source>/
caption-embed-queue   the same, for the shards of a site queue (GPU)
caption-similarity    cosine of each photo's two caption embeddings               -> caption_similarity in the flags table
caption-agreement     the same cosine against random pairs: card numbers, figures -> dataset/caption_agreement.json, dataset/assets/
caption-pca           PCA maps of the caption embeddings, per platform            -> assets/

# Publication
maps                  two maps (counts, PCA) of each subset, landscape and platforms -> assets/*.png
card                  dataset card, statistics computed from the index            -> README.md and stac/collection.json of the dataset
explorer              the sample of the explorer Space (plan, thumbs, assemble, publish) -> the Space and its data repository
verify                every file under 50 MB, one file per shard number, each photo once -> report, exit status 1 on failure
private               the images whose license does not allow sharing them, to the private repo -> the private dataset
```

The card's two sections on the Assessment photo evals (360° and location flags) read
`dataset/assessment_flags.json`, which the Assessment package writes from this dataset's `flags` table:
`georeset-assess photo-flags` (see the Assessment's `docs/evaluation.md`).

Every step is a command of one command line: `georeset-photos <command>` (or `python -m georeset_photos <command>`).
`georeset-photos --help` lists them, and `georeset-photos <command> --help` shows the options of one. The exit status
is 0 when the step finished, 1 when it failed (or `verify` found a problem), 2 on a usage error (an unknown command
or option, a bad value), and for `dispatch` 3 when its time budget is spent and 4 when an older dispatcher runs.
Inputs and work files come from the environment:
`PHOTOS_INPUTS` (folder with `raw/`, `ananthu/`, `data/photos/`), `PHOTOS_WORK` (work folder), `HF_TOKEN` (write
token, never committed).

Every Parquet file on the Hub stays under 50 MB so the Hub can preview it, and no folder holds more than 10,000
files. The Hub allows 128 commits per hour, so writes are batched: `CommitBuffer` sends about 1 GB per commit, and
the caption dispatcher is the only writer of the captions, at most one commit of up to 1,000 files every 10
minutes. A rate-limited commit (429) waits and tries again.

`fetch` resumes: photos already on the Hub with status `ok`, or refused for good (`http_403`, `http_404`,
`http_410`), are skipped. The captions resume from the Hub: a shard with a caption file is never captioned again.
