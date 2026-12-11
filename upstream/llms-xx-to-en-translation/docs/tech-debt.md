# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Coverage is 96 %, not the 100 % of the other GeoReSeT repositories. | The GPU backends, the Hub store and the benchmark downloaders (`backends.py`, `results_store.py`, `sources.py`, `metric_runtime.py`) were tested on Grid'5000, not in CI. | Test them against fakes of vLLM, the Hub and the downloads, then raise `fail_under` to 100. |
| `data/benchmark_inventory.json` names `GeoReSeT-Corpus-Fused`, since deleted. | It is the 2026-11-13 snapshot the coverage matrix and the published results were built from. | Leave it as the record of that run; `xx2en snapshot` now reads `GeoReSeT-Corpus`. |
| `MUTATION_FLOOR` is 0. | Mutation testing has not run on the nightly workflow yet. | Raise it to the first nightly score. |
| 43 files break some ruff rules, 12 break some ty rules, and vulture flags 29 names (listed under "Frozen debt" in `pyproject.toml`). Function complexity is capped at 5 only for new code. | The code was written to a looser rule set before it joined the GeoReSeT rules. | Fix a file, delete its entry. |
