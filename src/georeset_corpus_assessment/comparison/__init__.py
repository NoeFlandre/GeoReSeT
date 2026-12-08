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
    breakdown_section,
    gold_table,
    source_table,
)
from georeset_corpus_assessment.comparison.folders import (
    CONFIG_FILES,
    configs_for,
    folders_table,
    maps_section,
    source_revision_of,
)
from georeset_corpus_assessment.comparison.headline import headline_table, takeaways
from georeset_corpus_assessment.comparison.labellers import (
    pool_shared_section,
    relevance_section,
    shared_section,
)
from georeset_corpus_assessment.comparison.landscape_sections import (
    FLAT,
    FOLLOWED_CLASSES,
    THIRDS,
    LandscapeEval,
    eval_changes,
    landscape_conclusion,
    landscape_evals,
    landscape_section,
    pool_landscape_section,
    short_heading,
)
from georeset_corpus_assessment.comparison.pools import LEVELS, Variant, best_k
from georeset_corpus_assessment.comparison.readme import render_comparison
from georeset_corpus_assessment.comparison.results import results_section, results_table
from georeset_corpus_assessment.comparison.splicing import (
    folded,
    folded_section,
    pending_section,
    place_section,
    splice_quality,
    splice_section,
)

__all__ = [
    "CONFIG_FILES",
    "FLAT",
    "FOLLOWED_CLASSES",
    "GOLD_MIX",
    "LEVELS",
    "SMALL_SLICE",
    "THIRDS",
    "LandscapeEval",
    "Variant",
    "best_k",
    "breakdown_section",
    "configs_for",
    "eval_changes",
    "folded",
    "folded_section",
    "folders_table",
    "gold_table",
    "headline_table",
    "landscape_conclusion",
    "landscape_evals",
    "landscape_section",
    "maps_section",
    "pending_section",
    "place_section",
    "pool_landscape_section",
    "pool_shared_section",
    "relevance_section",
    "render_comparison",
    "results_section",
    "results_table",
    "shared_section",
    "short_heading",
    "source_revision_of",
    "source_table",
    "splice_quality",
    "splice_section",
    "takeaways",
]
