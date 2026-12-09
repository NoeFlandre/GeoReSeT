"""`image.sh`, the job scripts' image helper: the Hub token comes from the environment, not a fixed path."""

import subprocess
from pathlib import Path

import pytest

IMAGE_SH = Path(__file__).parents[1] / "src" / "georeset_common" / "files" / "image.sh"


def hub_token(home: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run image.sh's ``hub_token`` alone: sourcing the whole file would pull an image."""
    script = f"source <(sed -n '/^hub_token() {{/,/^}}/p' {IMAGE_SH}); hub_token"
    return subprocess.run(
        ["bash", "-c", script], env={"HOME": str(home), **env}, capture_output=True, text=True, check=False
    )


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
