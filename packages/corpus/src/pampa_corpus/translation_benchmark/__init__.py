"""The translation benchmark that chose NLLB-200 3.3B to translate the corpus into English.

Seventeen models translate five test sets (FLORES+ devtest, NTREX-128, Tatoeba, WMT22 and WMT23) from 87
corpus languages into English. Each translation is scored against its human reference (chrF++, COMET-22,
MetricX-24) and checked for failures (empty, repetition loop, length ratio, copy, wrong language). The
results are ``benchmarks/translation/`` in the PAMPA Corpus on the Hub.

* ``config``: the models and the languages, with every setting the runs used (``assets/``).
* ``testsets``: the test sets, at pinned revisions, as one table of segments.
* ``prompts`` and ``generate``: the prompt of each model, generation with vLLM or with the corpus's own
  NLLB pipeline (``pampa_corpus.translate``).
* ``score``: chrF++, the language identifier and the failure checks. COMET-22 and MetricX-24 run in their
  own environment (``scripts/translation_metrics.py``): their libraries pin versions this package cannot
  share.
* ``results``: the published tables, the same-sentence comparison and its Pareto frontiers.
* ``jobs``: the steps as Grid'5000 jobs run them.

First written in ``llms-xx-to-en-translation`` (see PROVENANCE.md), ported here with its flaws fixed:
NLLB's source codes (#464), the Qwen3.8 rows generated with thinking on (#465), the Tatoeba rows stored twice
or never generated (#466), and the card's averages (#467).
"""
