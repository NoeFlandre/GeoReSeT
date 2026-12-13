import pytest

from georeset_photos import inat_source_maps as inat

OLD = (
    "**Map 1, photos per cell.** For each H3 cell (resolution 5), the count of published photos, at most "
    "1,000. Each map shows the H3 cells of resolution 4 (about 1,800 km²), each with the mean of its cells, "
    "on the Equal Earth projection, which keeps the areas. On each map, light grey is land with no value, "
    "and white is sea."
)


def test_readme_takes_the_map_text_of_the_upstream_card():
    text = f"intro\n\n{OLD}\n\n**Map 2** ..."
    assert inat.readme(text) == f"intro\n\n{inat.MAP_TEXT}\n\n**Map 2** ..."
    assert "resolution 4" not in inat.MAP_TEXT


def test_readme_refuses_a_card_without_the_old_map_text():
    with pytest.raises(ValueError, match="Map 1"):
        inat.readme("no map text here")


def test_the_maps_keep_their_names():
    assert [hub for _, hub in inat.MAPS] == [
        "sources/inaturalist/assets/map.png",
        "sources/inaturalist/assets/diversity.png",
        "sources/inaturalist/assets/look.png",
    ]
