"""The Space's requirements.txt: what its pyproject.toml runs on, less what the Space's base image brings.

Shared by both explorer Spaces (each links it into its tests/).
"""

import re
import tomllib
from pathlib import Path

SPACE = Path(__file__).absolute().parents[1]
BASE_IMAGE = {"gradio", "spaces", "torch"}  # the ZeroGPU base image installs these


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower()


def test_the_requirements_are_the_pyprojects_less_the_base_images():
    project = tomllib.loads((SPACE / "pyproject.toml").read_text())
    runs_on = [*project["project"]["dependencies"], *project.get("dependency-groups", {}).get("gpu", [])]
    lines = (SPACE / "requirements.txt").read_text().splitlines()
    required = [line for line in lines if line and not line.startswith("#")]
    assert sorted(required) == sorted(r for r in runs_on if _name(r) not in BASE_IMAGE)
