"""`image.sh`, the job scripts' image helper: the Hub token comes from the environment, not a fixed path,
and the image is named by the last commit that touched the job's code."""

import subprocess
from pathlib import Path

import pytest

IMAGE_SH = Path(__file__).parents[1] / "src" / "georeset_common" / "files" / "image.sh"


def run(function: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run one of image.sh's functions alone: sourcing the whole file would pull an image."""
    script = f'source <(sed -n "/^{function}() {{/,/^}}/p" {IMAGE_SH}); {function} "$@"'
    return subprocess.run(
        ["bash", "-c", script, "bash", *args], env=env, capture_output=True, text=True, check=False
    )


def hub_token(home: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return run("hub_token", HOME=str(home), **env)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / ".hf_token").write_text("hf_home_file\n")
    return tmp_path


def test_hub_token_prefers_hf_token(home: Path) -> None:
    assert hub_token(home, HF_TOKEN="hf_env").stdout == "hf_env\n"


def test_hub_token_reads_the_file_named_by_hf_token_path(home: Path) -> None:
    other = home / "elsewhere"
    other.write_text("hf_other\n")

    assert hub_token(home, HF_TOKEN_PATH=str(other)).stdout == "hf_other\n"


def test_hub_token_defaults_to_the_home_file(home: Path) -> None:
    assert hub_token(home).stdout == "hf_home_file\n"


def test_hub_token_falls_back_to_the_hub_cache(tmp_path: Path) -> None:
    cache = tmp_path / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    (cache / "token").write_text("hf_cache\n")

    assert hub_token(tmp_path).stdout == "hf_cache\n"


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, path: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(f"{(repo / path).read_text() if (repo / path).exists() else ''}x")
    git(repo, "add", path)
    git(repo, "commit", "-qm", path)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def monorepo(tmp_path: Path) -> dict[str, str]:
    """A checkout whose commits touch, in order: the package, common, then another package."""
    git(tmp_path, "init", "-q")
    return {
        "root": str(tmp_path),
        "package": commit(tmp_path, "packages/corpus/a"),
        "common": commit(tmp_path, "packages/common/b"),
        "other": commit(tmp_path, "packages/photos/c"),
    }


def test_image_commit_is_the_head_without_paths(monorepo: dict[str, str]) -> None:
    assert run("image_commit", monorepo["root"]).stdout == f"{monorepo['other']}\n"


def test_image_commit_is_the_last_commit_that_touched_the_paths(monorepo: dict[str, str]) -> None:
    assert run("image_commit", monorepo["root"], "packages/corpus").stdout == f"{monorepo['package']}\n"
    both = run("image_commit", monorepo["root"], "packages/corpus", "packages/common")
    assert both.stdout == f"{monorepo['common']}\n"
