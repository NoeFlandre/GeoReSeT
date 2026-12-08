# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Most command handlers in `cli/` are marked `pragma: no cover`. | They wire Hub downloads, Grid'5000 jobs and GPU engines together, which unit tests cannot run. | Keep handlers thin: they parse options and call tested functions. Test the command line itself (options, help, exit codes) with a runner. |
| `retry.py` repeats the back-off of `tools/abaca.py`. | Jobs run the package from `code/src` alone, where `tools/` cannot be imported. | Accept: both are small and tested. Revisit if the back-off policy changes. |
| `src/georeset_corpus_assessment/retry.py`, `tools/abaca.py`, `tools/crap.py`, `tools/mutation.py`, `tools/card_check.py`, `scripts/g5k/image.sh` and their tests are copies of the GeoReSeT-Corpus files (`tests/test_retry.py` differs only in the package it imports). | One shared package would be a fourth thing to publish and pin, for a few hundred lines. | `make copies` (run in CI) fails when a copy drifts. Change the file in GeoReSeT-Corpus first, then copy it. |
| The work queue is a tree of folders on each site's home, claimed by atomic rename. | It needs nothing but a shared file system, which every site has. | Accept: it works and is tested. Revisit only if a site loses its shared home. |
| vLLM, the embedder and the GPU search (`engine.py`, `embedding.py`, `search.py`) are exercised on Grid'5000, not in CI. | They need a GPU. | The complexity cap (5) keeps their CRAP score under 6; the `check.sh` job runs on Grid'5000. |
| Each `ablate-knn` job downloads the English corpus and both rounds' decisions (about 11 GB) to flag sentences again. | The flags of 24 million sentences (about 450 MB, mostly ids) are not worth publishing for one audit. | Accept while the audit runs once; publish the flags beside the corpus if filters are used again. |
| 1,644 mutants survive (mutation score 86.7% on 2026-12-08, covered lines only). | Mutation testing ran by hand before the nightly gate existed. | Kill survivors module by module (`mutmut results`), and raise `MUTATION_FLOOR` as the score climbs. |
