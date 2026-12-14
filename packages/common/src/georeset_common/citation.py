"""The ``CITATION.cff`` each GeoReSeT dataset keeps at its root: the dataset, its authors and licences."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

EVERGREEN = "EVERGREEN, Inria, Univ. Montpellier, France"

# (family names, given names, affiliation), in the order the datasets and the preprint list them.
AUTHORS = (
    ("Flandre", "Noé Y.", EVERGREEN),
    ("Aniraj", "Ananthu", EVERGREEN),
    ("Interdonato", "Roberto", "CIRAD, UMR TETIS, Montpellier, France"),
    ("Riffaud de Turckheim", "Hugo", EVERGREEN),
    ("Beery", "Sara", "MIT CSAIL, Cambridge, MA, USA"),
    ("Lobry", "Sylvain", "Université Paris Cité, LIPADE, Paris, France"),
    ("Marcos", "Diego", EVERGREEN),
)


def _quoted(text: str) -> str:
    """YAML double-quoted scalar (JSON's string syntax is valid YAML)."""
    return json.dumps(text, ensure_ascii=False)


def _license_lines(licenses: Sequence[str]) -> list[str]:
    """One licence as a string, several as a list, none left out."""
    if len(licenses) == 1:
        return [f"license: {_quoted(licenses[0])}"]
    return ["license:", *(f"  - {_quoted(name)}" for name in licenses)] if licenses else []


def dataset_cff(
    *,
    repo_id: str,
    title: str,
    abstract: str,
    version: str,
    licenses: Sequence[str],
    keywords: Sequence[str],
) -> str:
    """Text of the ``CITATION.cff`` of the Hub dataset ``repo_id`` at ``version`` (its Hub tag).

    No ``licenses`` leaves the field out: for a dataset whose rows each keep their own license.
    """
    url = f"https://huggingface.co/datasets/{repo_id}"
    lines = [
        "cff-version: 1.2.0",
        'message: "If you use this dataset, please cite it as below."',
        "type: dataset",
        f"title: {_quoted(title)}",
        f"abstract: {_quoted(abstract)}",
        "authors:",
        *(
            f"  - family-names: {_quoted(family)}\n    given-names: {_quoted(given)}\n"
            f"    affiliation: {_quoted(affiliation)}"
            for family, given, affiliation in AUTHORS
        ),
        f"url: {_quoted(url)}",
        f"repository-artifact: {_quoted(url)}",
        'repository-code: "https://github.com/NoeFlandre/GeoReSeT"',
        f"version: {_quoted(version)}",
    ]
    lines += _license_lines(licenses)
    lines += ["keywords:", *(f"  - {_quoted(word)}" for word in keywords)]
    return "\n".join(lines) + "\n"
