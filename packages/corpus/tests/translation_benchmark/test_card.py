import re

import polars as pl

from pampa_corpus.translation_benchmark import card, config, results
from pampa_corpus.translation_benchmark.score import FLAGS


def _scores():
    rows = []
    models = config.read_models()
    for i, model in enumerate(models["model"]):
        for lang in ("fra_Latn", "deu_Latn"):
            for benchmark in config.TESTSETS:
                chrf = 40 + i + (10 if model == config.NLLB and lang == "fra_Latn" else 0)
                rows.append(
                    {"model": model, "benchmark": benchmark, "corpus_lang": lang, "segment_id": "0"}
                    | {"chrf_pp": float(chrf), "comet22": 0.8 + i / 100, "metricx24": 5.0 - i / 10}
                    | dict.fromkeys(FLAGS, False)
                )
    return pl.LazyFrame(rows), models


def test_the_card_fills_every_placeholder_and_draws_its_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(card.figures, "translation_pareto", lambda points, frontiers, higher, path: path)
    scores, models = _scores()
    text = card.write(scores, models, tmp_path).read_text()
    assert not re.search(r"\{[a-z_]+\}", text)
    assert "| **NLLB-200 3.3B** | 3.3B |" in text
    assert "on the same 10 segments in 2 languages" in text
    assert "| Model | FLORES+ | NTREX-128 | Tatoeba | WMT22 | WMT23 |" in text
    assert "; " not in text.split("## Citation")[0].replace("&#59;", "")
    assert "—" not in text


def test_numbers_quote_nllbs_place_and_gap():
    scores, models = _scores()
    rows = results.common(scores)
    numbers = card.numbers(scores, rows, results.points(rows, models))
    assert numbers["models"] == "17"
    assert numbers["nllb_best_languages"] == "1"  # its French is the best
    assert numbers["neural"] == "78"


def test_the_card_draws_its_figure_with_nllb_ringed(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(
        card.figures, "translation_pareto", lambda points, *rest: drawn.append(points) or rest[-1]
    )
    scores, models = _scores()
    card.write(scores, models, tmp_path)
    assert drawn[0].filter("chosen")["model"].to_list() == [config.NLLB]
