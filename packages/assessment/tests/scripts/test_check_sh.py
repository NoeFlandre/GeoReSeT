"""``scripts/g5k/check.sh``: ``make check`` runs on a copy of the whole repository, so the package's path
dependency on ``packages/common`` resolves, even when the code folder the job starts from is a link."""

import os
import shutil
import subprocess
from pathlib import Path

G5K = Path(__file__).parents[2] / "scripts" / "g5k"
# Stand-ins for the tools the job installs or runs: each logs where it ran and what it saw.
STUBS = {
    "curl": "#!/bin/sh\necho 'exit 0'\n",
    "uv": '#!/bin/sh\necho "uv $(pwd)" >> "$LOG"\n',
    "make": '#!/bin/sh\ntest -f ../common/pyproject.toml && echo "make $(pwd) common=yes" >> "$LOG"\n',
}


def test_check_runs_in_the_package_of_a_copy_of_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    scripts = repo / "packages" / "assessment" / "scripts" / "g5k"
    scripts.mkdir(parents=True)
    shutil.copy(G5K / "check.sh", scripts / "check.sh")
    (scripts / "common.sh").write_text('CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"\n')
    (repo / "packages" / "common").mkdir()
    (repo / "packages" / "common" / "pyproject.toml").touch()
    (tmp_path / "code").symlink_to("repo/packages/assessment")  # as deploy.sh links ~/gr-eval/code
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in STUBS.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "log"
    job = f"test-{os.getpid()}-{tmp_path.name}"
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "OAR_JOB_ID": job, "LOG": str(log)}

    out = subprocess.run(
        ["bash", str(tmp_path / "code" / "scripts" / "g5k" / "check.sh")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    copy = f"/tmp/gr-check-{job}/repo/packages/assessment"
    assert log.read_text().splitlines() == [f"uv {copy}", f"make {copy} common=yes"]
    assert out.strip() == "ALL CHECKS PASSED"
    assert not Path(f"/tmp/gr-check-{job}").exists()  # the copy goes when the job ends
