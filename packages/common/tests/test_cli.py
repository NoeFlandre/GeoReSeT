"""``georeset_common.cli``: what the packages' command lines share."""

import pytest

from georeset_common import cli


def test_one_of_passes_a_listed_value_through() -> None:
    assert cli.one_of(("eunis", "worldcover"))("worldcover") == "worldcover"


def test_one_of_names_the_choices_when_the_value_is_not_one() -> None:
    with pytest.raises(ValueError, match=r"^'maybe' is not one of yes, no$"):
        cli.one_of(("yes", "no"))("maybe")
