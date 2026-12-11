# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Most command handlers in `cli/` are marked `pragma: no cover`. | They wire Hub downloads, Grid'5000 jobs and GPU engines together, which unit tests cannot run. | Keep handlers thin: they parse options and call tested functions. Test the command line itself (options, help, exit codes) with a runner. |
| The work queue is a tree of folders on each site's home, claimed by atomic rename. | It needs nothing but a shared file system, which every site has. | Accept: it works and is tested. Revisit only if a site loses its shared home. |
| vLLM, the embedder and the GPU search (`engine.py`, `embedding.py`, `search.py`) are exercised on Grid'5000, not in CI. | They need a GPU. | The complexity cap (5) keeps their CRAP score under 6; the `check.sh` job runs on Grid'5000. |
| Each `ablate-knn` job downloads the English corpus and both rounds' decisions (about 11 GB) to flag sentences again. | The flags of 24 million sentences (about 450 MB, mostly ids) are not worth publishing for one audit. | Accept while the audit runs once; publish the flags beside the corpus if filters are used again. |
| 1,301 mutants survive (nightly mutation score 89.1%, floor 86%, on 2026-12-09, before the E0 modules); most are in `landscape_examples.py` (82), `card.py` (72), `location.py` (70), `landscape.py` (67) and `root_card.py` (62). | The tests check what each step produces, not every message, default and constant; the figures and cards hold most of them. | Kill survivors module by module (`mutmut results`), and raise `MUTATION_FLOOR` as the score climbs. |
