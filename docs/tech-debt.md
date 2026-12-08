# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| The SGLang engine and the chat-template tokenizer (`label/engine.py`, `label/tokenizer.py`) are outside coverage. | They need a GPU and the real model; CI has neither. | A short canary job on Grid'5000 before each labelling run. The complexity cap (5) keeps their CRAP score under 6 untested. |
| `tools/abaca.py`, `tools/crap.py`, `tools/mutation.py`, `tools/card_check.py`, `scripts/g5k/image.sh` and their tests are copied into the other two repositories. | One shared package would be a fourth thing to publish and pin, for a few hundred lines. | `make copies` in the other repositories fails when a copy drifts. Change the file here first, then copy it. |
| One-off job scripts and their dead code remain from v2.4. | They ran once to backfill the release. | Remove them ([#10](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/10)). |
| The explorer Space (`space/`) has its own environment on Python 3.12. | The Spaces Gradio runtime pins its Python. | Move it to the package's Python when the Space runtime offers 3.13. `make space` runs the same checks on it. |
| 432 mutants survive (mutation score 91.1% on 2026-12-08, before mutation testing skipped the code coverage excludes). | Mutation testing ran by hand before the nightly gate existed. | Kill survivors module by module (`mutmut results`), and raise `MUTATION_FLOOR` as the score climbs. |
| The build (`build/assemble.py`) still writes `landuse` into the rows. | v2.0 moved the labels to `labels/<round>/` with a one-off migration, since deleted; the build was not changed. | Write the rows without `landuse` and the current round's decisions beside them, before the next full rebuild. |
| `label/jobs.py`, `reshard.py` and `translation_drop.py` call `huggingface_hub` themselves instead of going through `georeset.hub`. | They predate the import-linter contract that keeps every other module off the Hub library. | Move their Hub calls into `hub.py`, then add the three modules to that contract in `pyproject.toml`. |
