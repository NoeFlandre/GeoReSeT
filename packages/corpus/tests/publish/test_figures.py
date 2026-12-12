import h3.api.basic_int as h3_int
import numpy as np
import polars as pl

from georeset.publish import figures, stats


def _cells(*points) -> np.ndarray:
    return np.array([h3_int.latlng_to_cell(lat, lon, 4) for lat, lon in points], np.uint64)


def test_world_map_writes_png(tmp_path):
    cells = _cells((48.85, 2.35), (0.0, 179.99))
    path = figures.world_map(
        cells, np.array([10.0, 5.0]), tmp_path / "a" / "map.png", "Sentences", _cells((-33.9, 18.4))
    )
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_world_map_names_the_resolution_of_its_cells(tmp_path, monkeypatch):
    labels = []
    colorbar = figures._colorbar
    monkeypatch.setattr(figures, "_colorbar", lambda *a: labels.append(a[-1]) or colorbar(*a))
    figures.world_map(_cells((48.85, 2.35)), np.array([1.0]), tmp_path / "4.png", "Sentences")
    figures.world_map(_cells((48.85, 2.35)), np.array([1.0]), tmp_path / "5.png", "Polygons", resolution=5)
    assert labels == ["Sentences per H3 cell (resolution 4)", "Polygons per H3 cell (resolution 5)"]


def test_world_map_draws_an_empty_subset(tmp_path):
    path = figures.world_map(np.array([], np.uint64), np.array([]), tmp_path / "map.png", "Photos")
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_pca_maps_write_png(tmp_path):
    cells, land = _cells((48.85, 2.35), (-33.9, 18.4)), _cells((40.0, -100.0))
    rgb = figures.rgb_map(
        cells, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.5]]), tmp_path / "rgb.png", land, "x"
    )
    pc = figures.diverging_map(cells, np.array([-1.0, 2.0]), 1.5, "PC1", tmp_path / "pc.png", land=land)
    assert rgb.read_bytes()[:4] == pc.read_bytes()[:4] == b"\x89PNG"


def test_language_bars_writes_png(tmp_path):
    top = pl.DataFrame({"language": ["fra_Latn", "eng_Latn"], "sentences": [10, 5]})
    path = figures.language_bars(top, tmp_path / "languages.png")
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_language_bars_say_what_they_count(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    top = pl.DataFrame({"language": ["srp_Cyrl", "srp_Latn"], "sentences": [10, 5]})
    figures.language_bars(top, tmp_path / "languages.png")
    ax = saved[0].axes[0]
    assert ax.get_title(loc="left") == "Sentences per language label (language + script), top 2"
    assert ax.get_xlabel() == "sentences"
    assert ax.xaxis.get_visible()


def test_long_captions_are_wrapped_to_the_map_width():
    text = figures._wrapped("word " * 60 + "\nshort")
    lines = text.split("\n")
    assert max(len(line) for line in lines) <= figures.CAPTION_WIDTH
    assert lines[-1] == "short"


def test_area_histogram_draws_a_png(tmp_path):
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [3.0, 50.0, 2e4, 7e6]}))
    path = figures.area_histogram(bins, 50.0, tmp_path / "areas.png")
    assert path.read_bytes().startswith(b"\x89PNG")
