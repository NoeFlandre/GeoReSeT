# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Many files break some ruff or ty rule, vulture flags some names, some files repeat code. | The code was written to a looser rule set before it joined the GeoReSeT rules (2026-12-09). | Each is listed under "Frozen debt" in `pyproject.toml`: fix it, delete its entry. New code meets the full bar. |
| Coverage is below the 100 % of the core GeoReSeT repositories. | Hosted CI cannot run the Grid'5000 and GPU paths. | Raise `fail_under` in `pyproject.toml` as tests are added. |
| Mutation testing keeps this repository's own sharded runner and baseline, not the GeoReSeT-common floor. | A full sweep is about fourteen thousand mutants, longer than one hosted runner lives. | Shrink `docs/quality/mutation-baseline.txt`; move to the common floor once one nightly run fits a runner. |
