"""Where the files of a source sit on the Hub.

Data, embeddings, scores and flags are one folder per platform: folder/<source>/. Captions and caption
embeddings are one folder per caption model, named by its alias (``georeset_common.layout.MODEL_ALIASES``),
then per platform: folder/<model>/<source>/.
"""

from __future__ import annotations

GEMMA = "gemma4"  # the captions of google/gemma-4-E4B-it
LFM = "lfm3_vl"  # the captions of LiquidAI/LFM3-VL-2B
CAPTION_MODELS = (GEMMA, LFM)
