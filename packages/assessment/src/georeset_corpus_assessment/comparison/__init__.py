"""The root card of the assessment dataset: what it is, how each eval works, results.

Every published pool has a place: EUNIS and WorldCover, on corpus sentences and on
photo captions. The card reads like a dataset paper in short: a summary, how to load
the data, the method, the results, the limitations and how to cite it.

- ``readme``: the whole card, from the pools' runs.
- ``pools``: what the card reads from one pool's run, and the pools of each eval.
- ``headline``: the best pool of each eval, and the findings drawn from the scores.
- ``results``: every method's scores at every level, pool by pool.
- ``folders``: the tables of each pool's folder, for the dataset configs.
- ``splicing``: sections folded and replaced in a published card.
"""

from georeset_corpus_assessment.comparison.folders import folder_files
from georeset_corpus_assessment.comparison.headline import takeaways
from georeset_corpus_assessment.comparison.pools import LEVELS, Variant, best_k
from georeset_corpus_assessment.comparison.readme import render_comparison
from georeset_corpus_assessment.comparison.results import results_exhibit
from georeset_corpus_assessment.comparison.splicing import (
    folded,
    splice_section,
)

__all__ = [
    "LEVELS",
    "Variant",
    "best_k",
    "folded",
    "folder_files",
    "render_comparison",
    "results_exhibit",
    "splice_section",
    "takeaways",
]
