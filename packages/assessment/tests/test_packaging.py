"""The package runs from ``code/src`` alone, as the Grid'5000 jobs run it.

``scripts/g5k/common.sh`` puts only the deployed ``src`` on the path and starts
from the job's home folder, so no module may import the repository's ``tools``.
"""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"
IMPORT_ALL = """
import importlib, pkgutil
import georeset_corpus_assessment as package
for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
    importlib.import_module(module.name)
"""


def test_every_module_imports_with_only_src_on_the_path(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", IMPORT_ALL],
        cwd=tmp_path,
        env={"PYTHONPATH": str(SRC)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
