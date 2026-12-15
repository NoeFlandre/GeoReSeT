"""``georeset_common.card``: what the three dataset cards share."""

import pytest

from georeset_common import card

LINK = "[`packages/photos`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos)"


def test_the_code_reference_is_the_link_alone_outside_a_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(card.IMAGE_ENV, raising=False)
    assert card.code_reference(LINK) == LINK


def test_the_code_reference_names_the_container_image_the_job_ran_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(card.IMAGE_ENV, "cr.hf.co/noeflandre/georeset-photos:abc")
    assert (
        card.code_reference(LINK)
        == f"{LINK}, run from the container image `cr.hf.co/noeflandre/georeset-photos:abc`"
    )


def test_the_image_comes_from_georeset_image() -> None:
    assert card.IMAGE_ENV == "GEORESET_IMAGE"
