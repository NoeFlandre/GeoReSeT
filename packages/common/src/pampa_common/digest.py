"""Content addresses: the SHA-256 of a text, the key the PAMPA datasets keep beside texts, prompts, vectors.

Standard library only, so the Grid'5000 helpers can use it.
"""

import hashlib


def sha256_text(text: str) -> str:
    """Hex SHA-256 of the exact UTF-8 bytes of ``text`` (no normalisation)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
