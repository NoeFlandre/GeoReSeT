"""``georeset_common.stac``: the STAC Collection every GeoReSeT dataset has at ``stac/collection.json``."""

import json
from datetime import UTC, datetime

from georeset_common import stac

LICENSES = {"ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/"}


def make(licenses: dict[str, str] = LICENSES) -> dict[str, object]:
    return stac.collection(
        repo_id="owner/GeoReSeT-Corpus",
        title="GeoReSeT Corpus",
        description="Sentences.",
        bbox=[-180.0, -80.0, 179.5, 83.0],
        interval=[None, datetime(2026, 7, 25, 21, 38, 32, tzinfo=UTC)],
        keywords=["openstreetmap"],
        licenses=licenses,
    )


def test_collection_is_a_stac_1_1_collection_of_the_dataset():
    document = make()
    assert document["type"] == "Collection"
    assert document["stac_version"] == "1.1.0"
    assert document["id"] == "owner-GeoReSeT-Corpus"
    assert document["extent"] == {
        "spatial": {"bbox": [[-180.0, -80.0, 179.5, 83.0]]},
        "temporal": {"interval": [[None, "2026-07-25T21:38:32Z"]]},
    }


def test_collection_links_itself_its_card_and_each_licence():
    links = {(link["rel"], link["href"]) for link in json.loads(json.dumps(make()))["links"]}
    page = "https://huggingface.co/datasets/owner/GeoReSeT-Corpus"
    assert links == {
        ("root", f"{page}/resolve/main/stac/collection.json"),
        ("self", f"{page}/resolve/main/stac/collection.json"),
        ("describedby", page),
        ("license", LICENSES["ODbL-1.0"]),
    }


def test_one_licence_is_named_and_several_are_other():
    assert make()["license"] == "ODbL-1.0"
    several = LICENSES | {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/"}
    assert make(licenses=several)["license"] == "other"


def test_write_puts_it_at_stac_collection_json(tmp_path):
    path = stac.write(tmp_path, make())
    assert path == tmp_path / "stac" / "collection.json"
    assert json.loads(path.read_text(encoding="utf-8")) == make()
