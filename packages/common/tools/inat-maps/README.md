# iNaturalist Landscape Filtering figures

`maps.py` draws the three maps and the score chart of the
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering) card
(`assets/map.png`, `assets/diversity.png`, `assets/look.png`, `assets/scores.png`). The maps are on H3 cells of resolution 5, the resolution of the
dataset's `h3_cell` and of its cap. All four use the look and the pampas green of every PAMPA figure (`pampa_common.worldmap`). The
dataset's own code is archived, so the figures are drawn here.

```bash
uv run --script maps.py /tmp/maps                      # reads the columns it needs from the Hub
uv run --script maps.py /tmp/maps --local ./copy       # or from a local copy of the dataset
uv run --with pytest --with-editable ../..[maps] --with huggingface_hub --with pyarrow pytest test_maps.py
```

Upload the four images to the card's `assets/` through a Hub pull request.
