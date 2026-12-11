import stat
from pathlib import Path

import pytest

from georeset_common import sync

PYPROJECT = """
[project]
name = "consumer"

[tool.georeset-common.files]
"scripts/g5k/image.sh" = "image.sh"
"docs/abaca.md" = "abaca.md"
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    return tmp_path


def test_every_shared_file_is_one_the_package_ships() -> None:
    assert sorted(sync.SHARED) == ["abaca.md", "encoder.py", "image.sh", "mkdocs.base.yml"]
    for name in sync.SHARED:
        assert sync.shared(name)


def test_targets_reads_the_table_of_the_repository(repo: Path) -> None:
    assert sync.targets(repo) == {Path("scripts/g5k/image.sh"): "image.sh", Path("docs/abaca.md"): "abaca.md"}


def test_targets_is_empty_without_the_table(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n')
    assert sync.targets(tmp_path) == {}


def test_targets_refuses_a_name_the_package_does_not_ship(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.georeset-common.files]\n"a.txt" = "nope.txt"\n')
    with pytest.raises(ValueError, match=r"nope\.txt"):
        sync.targets(tmp_path)


def test_write_writes_every_file_and_keeps_scripts_executable(repo: Path) -> None:
    assert sync.write(repo) == [Path("scripts/g5k/image.sh"), Path("docs/abaca.md")]
    assert (repo / "docs/abaca.md").read_text() == sync.shared("abaca.md")
    script = repo / "scripts/g5k/image.sh"
    assert script.read_text() == sync.shared("image.sh")
    assert script.stat().st_mode & stat.S_IXUSR


def test_write_leaves_a_matching_file_alone(repo: Path) -> None:
    sync.write(repo)
    assert sync.write(repo) == []


def test_drift_names_the_missing_and_changed_files_and_writes_nothing(repo: Path) -> None:
    sync.write(repo)
    (repo / "docs/abaca.md").write_text("edited in place\n")
    (repo / "scripts/g5k/image.sh").unlink()
    assert sync.drift(repo) == [Path("scripts/g5k/image.sh"), Path("docs/abaca.md")]
    assert not (repo / "scripts/g5k/image.sh").exists()


def test_main_writes_then_checks(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repo)
    assert sync.main([]) == 0
    assert "scripts/g5k/image.sh" in capsys.readouterr().out
    assert sync.main(["--check"]) == 0
    (repo / "docs/abaca.md").write_text("edited in place\n")
    assert sync.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "docs/abaca.md" in out
    assert "python -m georeset_common.sync" in out
