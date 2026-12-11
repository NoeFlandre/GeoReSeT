"""Where the files of a source sit on the Hub.

Data, embeddings, scores and flags are one folder per platform: folder/<source>/. Captions and caption
embeddings are one folder per caption model, named by its alias (``georeset_common.layout.MODEL_ALIASES``),
then per platform: folder/<model>/<source>/.
"""

from __future__ import annotations

GEMMA = "gemma4"  # the captions of google/gemma-4-E4B-it
LFM = "lfm3_vl"  # the captions of LiquidAI/LFM3-VL-2B
CAPTION_MODELS = (GEMMA, LFM)

# What `caption_agreement` writes into dataset/ for the card: its numbers, then its two figures under assets/.
CAPTION_AGREEMENT = "caption_agreement.json"
CAPTION_AGREEMENT_HISTOGRAM = "assets/caption_similarity_histogram.png"
CAPTION_AGREEMENT_MAP = "assets/caption_similarity_map.png"
# What the Assessment package (`georeset-assess photo-flags`) writes into dataset/: the photo evals on
# the flags.
ASSESSMENT_EVALS = "assessment_flags.json"
