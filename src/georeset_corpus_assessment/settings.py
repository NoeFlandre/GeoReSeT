"""Pinned sources, model and run size of the evaluation."""

from __future__ import annotations

from georeset_corpus_assessment.identifiers import Revision

SOURCE_DATASET = "NoeFlandre/GeoReSeT-Corpus"
SOURCE_DATASET_REVISION = Revision("2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e")
SOURCE_DATASET_TAG = "v2.2"  # the corpus tag on SOURCE_DATASET_REVISION
# The corpus vectors keyed by text (``embeddings/``: text_sha256, vector), from v2.3 on.
EMBEDDINGS_REVISION = "v2.3"
# Labelling rounds: one land-use decision per sentence (`yes`, `no` or `failed`).
LABELLING_ROUNDS = {
    "lfm25-dspark-p2fb4856": "labels/lfm25-dspark-p2fb4856/decisions.parquet",
    "gemma4-e4b-p2fb4856": "labels/gemma4-e4b-p2fb4856/decisions.parquet",
}
# How each labelling round reads on the cards.
LABELLER_NAMES = {
    "lfm25-dspark-p2fb4856": "LFM2.5-2.6B",
    "gemma4-e4b-p2fb4856": "Gemma 4 E4B-it",
}
# How each labelling round names the Hub folders of its pools.
ROUND_FOLDERS = {
    "lfm25-dspark-p2fb4856": "lfm",
    "gemma4-e4b-p2fb4856": "gemma",
}
# The round behind the published `landuse-yes-lfm/` and `landuse-no-lfm/` pools.
DEFAULT_ROUND = "lfm25-dspark-p2fb4856"
# The pool is either the sentences labelled land use (`yes`) or the others (`no`).
LANDUSE_CHOICES = ("yes", "no")
RESULTS_DATASET = "NoeFlandre/GeoReSeT-Corpus-Assessment"
PHOTO_DATASET = "NoeFlandre/GeoReSeT-geotagged-photos"
# Last commit before the shard renumber of 2026-12-02 ("Update the dataset card").
# The photo tables were fetched by their pre-renumber names; read and cite this
# revision so later renames and deletes on `main` cannot change the inputs.
PHOTO_DATASET_REVISION = Revision("67fb36de102a1f0c49e1a011dafeb5fde3a30795")
# The photos' landscape scores are read after the shard renumber, where they sit in
# a few thousand files instead of about 19,000, so one download stays well under the
# Hub's request limits. Photos are joined by platform and id, which do not change.
PHOTO_SCORES_REVISION = Revision("4e691a2fc5e8e1407ff6ec49c28b3512b8f17068")


MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = Revision("c202236235762e1c871ad0ccb60c8ee5ba337b9a")
DTYPE = "bfloat16"
ENGINE = "vllm==0.34.0"
MAX_NEW_TOKENS = 4096
# Kept at 1.1 from the earlier runs so model comparisons stay fair.
REPETITION_PENALTY = 1.1
# The chat template reasons inside <think> unless this is False.
ENABLE_THINKING = False
MAX_MODEL_LEN = 16384

SEED = 42
LIMIT = 100_000
ITEM_SIZE = 250
LEGEND_URL = "https://zenodo.org/records/16985100/files/eunis_legend_detailed.csv"

# Abaca GPU clusters that accept this account's abaca jobs (the others answer "only
# besteffort") with bfloat16 (Ampere or newer) and room for the 18 GB model: at least
# 40 GB, except Grenoble's 24 GB L4 (vercors16), where the engine fits fewer
# sequences. Not graffiti (RTX 2080 Ti), grue (T4) nor grele (torch fails there).
CLUSTERS: dict[str, tuple[str, ...]] = {
    "nancy": ("granite", "gres", "gruss", "grat"),
    "grenoble": ("vercors17", "vercors16"),
    "rennes": ("abacus25", "abacus4"),
    "sophia": ("musa", "esterel41"),
}

# Text quality audit (quality.py): a stratified sample per source and language, scored
# with GlotLID, the fastText language identifier of the Hub model below.
QUALITY_SAMPLE_SIZE = 3000
CAPTION_LANGUAGE = "eng_Latn"
GLOTLID_MODEL = "cis-lmu/glotlid"
GLOTLID_FILE = "model_v3.bin"
GLOTLID_REVISION = Revision("e9592e0a9bc3b6f2a946de94faaa188d1dd6f522")
