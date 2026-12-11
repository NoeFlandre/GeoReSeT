"""The Grid'5000 job scripts download from the Hub in Xet's high-performance mode.

Measured on 1.2 GB: 103 to 124 MB/s by default, 155 MB/s with HF_XET_HIGH_PERFORMANCE=1 (issue
NoeFlandre/GeoReSeT-Corpus#155). Xet checks every chunk's hash, so the files are the same.
"""

from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).parents[1] / "scripts" / "g5k").glob("*.sh"))
HUB_JOBS = [script for script in SCRIPTS if "HF_HOME=" in script.read_text()]


def test_some_job_script_downloads_from_the_hub() -> None:
    assert HUB_JOBS


@pytest.mark.parametrize("script", HUB_JOBS, ids=lambda script: script.name)
def test_every_job_that_downloads_uses_xet_high_performance(script: Path) -> None:
    assert "HF_XET_HIGH_PERFORMANCE=1" in script.read_text()
