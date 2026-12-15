"""A dataset card's YAML header in block style, the layout the three cards share, without a YAML dependency.

Text is written plain when YAML reads it back as the same text, and JSON-quoted (valid YAML) otherwise.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

_PLAIN = re.compile(r"^[A-Za-z_][\w .()/'-]*$")
_YAML_WORDS = frozenset({"yes", "no", "on", "off", "true", "false", "null", "y", "n", "~"})


def _text(text: str) -> str:
    plain = _PLAIN.match(text) and text.lower() not in _YAML_WORDS and not text.endswith(" ")
    return text if plain else json.dumps(text, ensure_ascii=False)


def _scalar(value: object) -> str:
    """A scalar as YAML: booleans and numbers as JSON writes them, text by `_text`."""
    if isinstance(value, bool | int | float):
        return json.dumps(value)
    return _text(str(value))


def _entry(key: str, item: object, indent: str) -> list[str]:
    """The lines of one ``key: item`` of a mapping."""
    if isinstance(item, list) and not item:
        return [f"{indent}{key}: []"]
    if isinstance(item, list):
        return [f"{indent}{key}:", *_items(item, indent)]
    if isinstance(item, dict):
        return [f"{indent}{key}:", *_mapping(item, indent + "  ")]
    return [f"{indent}{key}: {_scalar(item)}"]


def _mapping(value: Mapping[str, object], indent: str) -> list[str]:
    return [line for key, item in value.items() for line in _entry(key, item, indent)]


def _items(value: list[object], indent: str) -> list[str]:
    """The lines of a list: ``- item``, a mapping's first key on the dash line."""
    lines: list[str] = []
    for item in value:
        if isinstance(item, dict):
            first, *rest = _mapping(item, indent + "  ")
            lines += [f"{indent}- {first.removeprefix(indent + '  ')}", *rest]
        else:
            lines.append(f"{indent}- {_scalar(item)}")
    return lines


def dump(meta: Mapping[str, object]) -> str:
    """The YAML of ``meta`` (between a card's ``---`` lines), in block style, without a final newline."""
    return "\n".join(_mapping(meta, ""))
