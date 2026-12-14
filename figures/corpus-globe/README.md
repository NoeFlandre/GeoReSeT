# Corpus hex globe

The [GeoReSeT Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) on a globe: each H3 cell
with sentences is a column, its height the log of its sentence count and its colour the card map's bin on
the shared blue ramp. Land with no sentence is light grey and the background is the maps' paper
(`georeset_common.worldmap`). Rendered with [Blender](https://www.blender.org) (Cycles, CPU) as a still and
as a turntable loop of one full turn.

| file | does |
|---|---|
| `cells.py` | downloads the Corpus `data/` once, counts sentences per H3 cell as the card map does, colours them and writes `cells-res<R>.npz` |
| `globe.py` | Blender script: builds the sea, the land tiles and one prism per cell from the `.npz`, then renders the still or the loop's frames |
| `Makefile` | runs both, then encodes the frames to MP4 (H.264) and WebM (VP9) |

*Table: the files of this folder.*

## Rebuild

Needs [uv](https://docs.astral.sh/uv/), Blender 5.3 (`BLENDER=/path/to/blender` if not on the `PATH`; the
Linux tarball runs headless) and ffmpeg. A still takes about 4 minutes and a 240-frame loop about 20 on 4
CPU cores.

```bash
cd figures/corpus-globe
make all CACHE=/path/to/cache                            # the card map's cells (resolution 5)
make all CACHE=/path/to/cache RESOLUTION=3 GAP=0.12      # coarser cells, with a seam between them
make still CACHE=/path/to/cache REVISION=<commit or tag> # a pinned Corpus revision
```

Outputs go to `out/` (not tracked). `cells.py` prints the Corpus commit it counted and the number of
sentences, which must match the card.
