"""Licenses and credits of the photos, for showing them in public.

Only openly licensed photos are shown or shared: Creative Commons licenses, CC0, the Public Domain Mark, CDLA
Permissive and the other free licenses of Wikimedia Commons and Flickr (GNU FDL, Free Art License, ...).
`license_of` names and links the license of a row, or returns None for "All Rights Reserved", "Do not reuse",
an empty license and anything it does not know; `is_open` says whether a photo may be shared. Each platform
has a public home and, when its photos have pages of their own, a link to each photo's page, which names the
author.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class License:
    """A license: its short code, its name and the URL of its deed."""

    code: str  # e.g. by-nc-sa, cc0, pdm, cdla
    name: str  # e.g. CC BY-NC-SA 2.0
    url: str  # the license deed


@dataclass(frozen=True)
class Platform:
    """A photo platform: its name, home page, photo page pattern and anonymous credit."""

    name: str
    home: str
    page: str | None  # a photo's page, with {id} for its photo_id; None when photos have no page
    anonymous: str  # the credit when the author is not known


PLATFORMS: dict[str, Platform] = {
    "flickr": Platform(
        "Flickr", "https://www.flickr.com", "https://www.flickr.com/photo.gne?id={id}", "Author on Flickr"
    ),
    "inaturalist": Platform(
        "iNaturalist",
        "https://www.inaturalist.org",
        "https://www.inaturalist.org/photos/{id}",
        "Author on iNaturalist",
    ),
    "mapillary": Platform(
        "Mapillary",
        "https://www.mapillary.com",
        "https://www.mapillary.com/app/?pKey={id}",
        "© Mapillary contributors",
    ),
    "wikimedia": Platform(
        "Wikimedia Commons", "https://commons.wikimedia.org", None, "Author on Wikimedia Commons"
    ),
    "iwildcam": Platform(
        "iWildCam",
        "https://github.com/visipedia/iwildcam_comp",
        None,
        "Wildlife Conservation Society, iWildCam",
    ),
    "snapshotusa": Platform(
        "Snapshot USA", "https://www.snapshot-usa.org", None, "Snapshot USA contributors"
    ),
    "wildobs": Platform("WildObs", "https://wildobs.org.au", None, "WildObs contributors"),
    "wildlife_insights": Platform(
        "Wildlife Insights", "https://www.wildlifeinsights.org", None, "Wildlife Insights contributors"
    ),
}

_FIXED: dict[str, License] = {
    "cc0": License("cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "public domain mark": License(
        "pdm", "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/"
    ),
    "cdla permissive": License("cdla", "CDLA Permissive 1.0", "https://cdla.dev/permissive-1-0/"),
    "no known copyright restrictions": License(
        "nkcr", "No known copyright restrictions", "https://www.flickr.com/commons/usage/"
    ),
    "united states government work": License(
        "usgov", "US Government Work", "https://www.usa.gov/government-copyright"
    ),
    # The free licenses of Wikimedia Commons, as its license templates name them
    "gfdl": License("gfdl", "GNU FDL", "https://www.gnu.org/licenses/fdl-1.3.html"),
    "gpl": License("gpl", "GNU GPL", "https://www.gnu.org/licenses/gpl-3.0.html"),
    "fal": License("fal", "Free Art License", "https://artlibre.org/licence/lal/en/"),
    "cecill": License("cecill", "CeCILL", "https://cecill.info/licences.en.html"),
    "ogl": License(
        "ogl",
        "Open Government Licence",
        "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
    ),
    "bsd": License("bsd", "BSD", "https://commons.wikimedia.org/wiki/Template:BSD"),
    "odbl": License("odbl", "ODbL", "https://opendatacommons.org/licenses/odbl/1-0/"),
    "godl india": License("godl-india", "GODL India", "https://data.gov.in/Godl"),
    "attribution": License(
        "attribution", "Attribution", "https://commons.wikimedia.org/wiki/Template:Attribution"
    ),
}
_CURRENT_CC = "4.0"  # the deed a Creative Commons license without a version links to
# "cc by nc sa" (or the retired "cc sa"), then versions (the first counts), then a port: "cc by sa 3.0 2.5 nl"
_CC = re.compile(
    r"cc (?P<parts>by(?: (?:nc|sa|nd))*|sa)(?: (?P<version>\d\.\d))?(?: \d\.\d)*(?: (?P<port>[a-z]{2,3}))?"
)


def license_of(raw: str | None) -> License | None:
    """The open license that `raw` names, or None ("All Rights Reserved", empty, or unknown).

    Creative Commons names come in many spellings: "CC-BY-NC", "CC BY SA 3.0 nl" (a national port), "CC BY SA
    4.0 3.0 2.5 2.0 1.0" (any of these versions, so the first one).
    """
    words = " ".join(re.split(r"[\s_-]+|(?<=\d)(?=[a-z])", (raw or "").strip().lower()))
    match = _CC.fullmatch(words)
    return _FIXED.get(re.sub(r" \d\.\d$", "", words)) or (_creative_commons(match) if match else None)


# The licenses the Hub's card metadata knows (huggingface.co/docs/hub/repositories-licenses) that photos carry
HUB_LICENSES = frozenset(
    {
        *(f"cc-{code}-{version}" for code in ("by", "by-nc") for version in ("2.0", "3.0", "4.0")),
        "cc-by-2.5",
        "cc-by-nc-sa-2.0",
        "cc-by-nc-sa-3.0",
        "cc-by-nc-sa-4.0",
        "cc-by-nc-nd-3.0",
        "cc-by-nc-nd-4.0",
        "cc-by-nd-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "cc0-1.0",
        "gfdl",
        "gpl",
        "odbl",
        "bsd",
    }
)
_DEED_VERSION = re.compile(r"/licenses/[a-z-]+/(\d\.\d)/")


def hub_license(raw: str | None) -> str | None:
    """The Hub's id of the license that `raw` names (``cc-by-sa-4.0``), or None when the Hub has none."""
    found = license_of(raw)
    if found is None:
        return None
    version = _DEED_VERSION.search(found.url)
    hub_id = f"cc-{found.code}-{version[1]}" if version else {"cc0": "cc0-1.0"}.get(found.code, found.code)
    return hub_id if hub_id in HUB_LICENSES else None


def is_open(raw: str | None) -> bool:
    """Whether a photo of license `raw` may be shared: its license is one `license_of` knows."""
    return license_of(raw) is not None


def _creative_commons(match: re.Match[str]) -> License:
    code = match["parts"].replace(" ", "-")
    version, port = match["version"], match["port"]
    name = " ".join(filter(None, ["CC", code.upper(), version, port and port.upper()]))
    deed = f"{version or _CURRENT_CC}/" + (f"{port}/" if port else "")
    return License(code, name, f"https://creativecommons.org/licenses/{code}/{deed}")


def source_page(platform: str, photo_id: str) -> str:
    """The photo's own page when it has one (it names the author), or the home of its collection."""
    entry = PLATFORMS[platform]
    return entry.page.format(id=photo_id) if entry.page else entry.home


MAX_AUTHOR = 80  # longer author fields hold licence text, not a name (Wikimedia Commons)


def credit(platform: str, author: str | None) -> str:
    """The credit line of a photo: its author when known, else what the platform asks for.

    An author field longer than ``MAX_AUTHOR`` is licence text: the credit then points to the source page.
    """
    entry = PLATFORMS[platform]
    return f"{author}, via {entry.name}" if author and len(author) <= MAX_AUTHOR else entry.anonymous
