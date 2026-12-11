"""The dispatcher's Grid'5000 job script: valid shell that runs this package's dispatcher."""

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "dispatch_job.sh"


def test_the_script_parses_and_runs_the_dispatcher_of_this_package():
    bash = shutil.which("bash")
    assert bash
    subprocess.run([bash, "-n", str(SCRIPT)], check=True)  # noqa: S603 (our own script, syntax check only)
    text = SCRIPT.read_text(encoding="utf-8")
    assert '--project "$COMMON" --frozen --no-dev' in text
    assert 'python -m georeset_common.dispatch run "$CONFIG"' in text
