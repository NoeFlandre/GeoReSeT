# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Many files break some ruff or ty rule, vulture flags some names, some files repeat code. | The code was written to a looser rule set before it joined the GeoReSeT rules (2026-12-09). | Each is listed under "Frozen debt" in `pyproject.toml`: fix it, delete its entry. New code meets the full bar. |
| Coverage is below the 100 % of the core GeoReSeT repositories. | Hosted CI cannot run the Grid'5000, GPU and live-publication paths. | Raise `fail_under` in `pyproject.toml` as tests are added. |
| CRAP and mutation keep this repository's own gates (`scripts/quality/crap_score.py`, `scripts/quality/mutation_gate.py`), not the GeoReSeT-common ones. | They are stricter: per-function complexity and coverage caps over the nested preprocessing package too, and source-bound equivalence reviews. | Move to the common gates once they cover nested packages and equivalence reviews. |
| The project runs on Python 3.12, so the GeoReSeT-common tools run through `uvx` on 3.13. | The project supports 3.12 (`requires-python`), and the Grid'5000 jobs use that interpreter. | Move to 3.13 once the Grid'5000 jobs are checked on it. |
| The wheel builds with hatchling, not `uv_build`. | The wheel ships the Natural Earth maps and the hero images from outside the package, which `uv_build` cannot force-include. | Move the assets into the package, then switch to `uv_build`. |
