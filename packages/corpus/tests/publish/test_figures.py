import polars as pl

from pampa_corpus.publish import figures, stats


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


def test_area_histogram_draws_a_png(tmp_path):
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [3.0, 50.0, 2e4, 7e6]}))
    path = figures.area_histogram(bins, 50.0, tmp_path / "areas.png")
    assert path.read_bytes().startswith(b"\x89PNG")
