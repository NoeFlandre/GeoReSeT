# iNaturalist Landscape Filtering maps

`maps.py` draws the three maps of the
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering) card
(`assets/map.png`, `assets/diversity.png`, `assets/look.png`) on H3 cells of resolution 5, the resolution of the
dataset's `h3_cell` and of its cap, in the look of every GeoReSeT map (`georeset_common.worldmap`). The
dataset's own code is archived, so the maps are drawn here.

```bash
uv run --script maps.py /tmp/maps                      # reads the columns it needs from the Hub
uv run --script maps.py /tmp/maps --local ./copy       # or from a local copy of the dataset
uv run --with pytest --with-editable ../..[maps] --with huggingface_hub --with pyarrow pytest test_maps.py
```

Upload the three images to the card's `assets/` through a Hub pull request.
