"""Identifiers with types of their own, so that the type checker catches one passed for another."""

from __future__ import annotations

from typing import NewType

# A pinned commit of a Hub repo (40 hex digits): never a branch or a tag, which move.
Revision = NewType("Revision", str)
# An H3 cell, as the hex string h3 writes (``851fb467fffffff``): never a place's name or a sentence's id.
Cell = NewType("Cell", str)
