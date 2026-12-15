"""What the three dataset cards share. Standard library only."""

from __future__ import annotations

import os

IMAGE_ENV = "GEORESET_IMAGE"  # set in a container image's jobs: the image they run from


def code_reference(code: str) -> str:
    """``code`` (the card's link to the package's code), with the container image the job ran from, if any."""
    image = os.environ.get(IMAGE_ENV)
    return f"{code}, run from the container image `{image}`" if image else code
