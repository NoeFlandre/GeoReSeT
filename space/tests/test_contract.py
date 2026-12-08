"""The fixture of these tests has the shape of the folder ``georeset explorer-build`` writes (contract.py)."""

from pathlib import Path

from tests.contract import contract, describe


def test_the_fixture_has_the_shape_the_builder_writes(data: Path) -> None:
    assert describe(data) == contract()
