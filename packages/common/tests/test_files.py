"""``georeset_common.files``: a file is replaced whole or not at all."""

from pathlib import Path

import pytest

from georeset_common import files


def test_replacing_swaps_the_file_in_at_once_and_leaves_no_temporary(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    path.write_text("old")
    with files.replacing(path) as temporary:
        temporary.write_text("new")
        assert path.read_text() == "old"  # a reader sees the old file until the block ends
    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_replacing_keeps_the_file_type_suffix_last(tmp_path: Path) -> None:
    with files.replacing(tmp_path / "vectors.parquet") as temporary:
        assert temporary.name == "vectors.parquet.tmp"
        temporary.touch()


def test_replacing_keeps_the_old_file_and_drops_the_temporary_when_the_block_fails(tmp_path: Path) -> None:
    path = tmp_path / "table.parquet"
    path.write_text("old")

    def write_half() -> None:
        with files.replacing(path) as temporary:
            temporary.write_text("half")
            raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        write_half()
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["table.parquet"]


def test_replacing_tolerates_a_block_that_wrote_nothing_before_failing(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="down"), files.replacing(tmp_path / "a.bin"):
        raise OSError("down")
    assert not list(tmp_path.iterdir())
