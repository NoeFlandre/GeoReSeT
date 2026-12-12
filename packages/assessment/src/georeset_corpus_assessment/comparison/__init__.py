"""The root card of the assessment dataset: what it is, how each eval works, results.

Every published pool has a place: EUNIS and WorldCover, on corpus sentences and on
photo captions. The card reads like a dataset paper in short: a summary, how to load
the data, the method, the results, the limitations and how to cite it.

- ``readme``: the whole card, from the pools' runs.
- ``pools``: what the card reads from one pool's run, and the pools of each eval.
- ``headline``: the best pool of each eval, and the findings drawn from the scores.
- ``results``: every method's scores at every level, pool by pool.
- ``by_source``: the scores per source and the gold classes of each eval.
- ``landscape_sections``: the photo evals' scores by landscape score.
- ``labellers``: the land-use label and the two labellers compared.
- ``folders``: each pool's folder, maps and dataset configs.
- ``splicing``: sections folded, placed and replaced in a published card.
"""

from georeset_corpus_assessment.comparison.by_source import (
    GOLD_MIX,
    SMALL_SLICE,
)
from georeset_corpus_assessment.comparison.folders import (
    folder_files,
    source_revision_of,
)
from georeset_corpus_assessment.comparison.headline import takeaways
from georeset_corpus_assessment.comparison.labellers import (
    pool_shared_section,
)
from georeset_corpus_assessment.comparison.landscape_sections import (
    THIRDS,
    LandscapeEval,
    eval_changes,
    landscape_evals,
    pool_landscape_section,
    short_heading,
)
from georeset_corpus_assessment.comparison.pools import LEVELS, Variant, best_k
from georeset_corpus_assessment.comparison.readme import render_comparison
from georeset_corpus_assessment.comparison.results import results_exhibit
from georeset_corpus_assessment.comparison.splicing import (
    folded,
    place_section,
    splice_quality,
    splice_section,
)

__all__ = [
    "GOLD_MIX",
    "LEVELS",
    "SMALL_SLICE",
    "THIRDS",
    "LandscapeEval",
    "Variant",
    "best_k",
    "eval_changes",
    "folded",
    "folder_files",
    "landscape_evals",
    "place_section",
    "pool_landscape_section",
    "pool_shared_section",
    "render_comparison",
    "results_exhibit",
    "short_heading",
    "source_revision_of",
    "splice_quality",
    "splice_section",
    "takeaways",
]
