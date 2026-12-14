# ruff: noqa: INP001, T201  (a script, not a package; it prints what it wrote)
"""The globe's geometry: every H3 cell with sentences, its height and colour, and the grey land cells.

Downloads the Corpus sentences' ``data/`` folder from the Hub in one ``snapshot_download`` (only the
``lat`` and ``lon`` columns are read), counts the sentences per H3 cell exactly as the card map does
(``georeset.publish.report.cell_counts``), colours them with the card map's bins on the shared blue ramp
(``georeset_common.worldmap``) and writes ``cells.npz`` for ``globe.py``, which needs only numpy.

    uv run --project packages/corpus python figures/corpus-globe/cells.py --cache /path/to/cache

``--resolution`` coarsens the card map's cells to their parent cells (fewer, larger hexagons).
"""

import argparse
import json
from pathlib import Path

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
from georeset_common import worldmap
from georeset_common.world import land_cells
from huggingface_hub import HfApi, snapshot_download
from matplotlib.colors import BoundaryNorm, to_rgb

from georeset.build.release import REPO
from georeset.publish import geo, stats
from georeset.publish.report import cell_counts

HERE = Path(__file__).parent


def sentence_counts(root: Path, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Sentences per H3 cell at ``resolution``: the card map's counts, summed into parent cells if coarser."""
    cells, counts = cell_counts(stats.points(pl.scan_parquet(root / "data" / "*" / "*" / "*.parquet")))
    if resolution == geo.CELL_RESOLUTION:
        return cells, counts
    parents = np.fromiter((h3_int.cell_to_parent(int(c), resolution) for c in cells), np.uint64, len(cells))
    summed = pl.DataFrame({"cell": parents, "n": counts}).group_by("cell").agg(pl.col("n").sum()).sort("cell")
    return summed["cell"].to_numpy(), summed["n"].to_numpy()


def rings(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's corners as (lat, lon) in degrees, flattened, and how many corners each cell has."""
    boundaries = [h3_int.cell_to_boundary(int(c)) for c in cells]
    sizes = np.fromiter((len(b) for b in boundaries), np.int32, len(boundaries))
    return np.array([p for b in boundaries for p in b], np.float64).reshape(-1, 2), sizes


def colours(counts: np.ndarray) -> tuple[np.ndarray, list[int], list[str]]:
    """Each count's colour (sRGB, 0-1) in the card map's log bins on the blue ramp; the bins; their names."""
    edges = worldmap.log_edges(float(counts.max()), worldmap.LEVELS)
    bins = len(edges) - 1
    cmap = worldmap.ramp(worldmap.RAMP, bins)
    return cmap(BoundaryNorm(edges, bins)(counts))[:, :3], edges, worldmap.edge_labels(edges)


def main() -> None:
    """Count, colour and write the cells of the arguments' Corpus revision and resolution."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True, help="where data/ goes (about 9 GB)")
    parser.add_argument("--revision", default="main", help="the Corpus revision (branch, tag or commit)")
    parser.add_argument("--resolution", type=int, default=geo.CELL_RESOLUTION, help="H3 resolution")
    parser.add_argument("--out", type=Path, default=HERE / "cells.npz")
    args = parser.parse_args()

    commit = (
        HfApi().dataset_info(REPO, revision=args.revision).sha
    )  # pinned, so the counts say what they show
    root = Path(
        snapshot_download(
            REPO, repo_type="dataset", revision=commit, allow_patterns=["data/**"], local_dir=args.cache
        )
    )
    cells, counts = sentence_counts(root, args.resolution)
    land = np.setdiff1d(land_cells(args.resolution), cells)
    corners, sizes = rings(cells)
    land_corners, land_sizes = rings(land)
    rgb, edges, labels = colours(counts)
    meta = {
        "repo": REPO,
        "revision": commit,
        "resolution": args.resolution,
        "sentences": int(counts.sum()),
        "cells": len(cells),
        "edges": edges,
        "labels": labels,
        "land": to_rgb(worldmap.LAND),
        "paper": to_rgb(worldmap.SURFACE),
    }
    np.savez_compressed(
        args.out,
        counts=counts,
        corners=corners,
        sizes=sizes,
        rgb=rgb,
        land_corners=land_corners,
        land_sizes=land_sizes,
        meta=json.dumps(meta),
    )
    print(json.dumps(meta | {"land_cells": len(land)}, indent=1))


if __name__ == "__main__":
    main()
