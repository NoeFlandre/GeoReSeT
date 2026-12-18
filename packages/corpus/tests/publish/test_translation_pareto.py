from pathlib import Path

import polars as pl
import pytest

from pampa_corpus.publish import translation_pareto as tp


def _row(model, lang, segment, chrf, *, comet=0.8, metricx=3.0, benchmark="flores", version="5"):
    return {
        "model": model,
        "benchmark": benchmark,
        "corpus_lang": lang,
        "segment_id": segment,
        "prompt_version": version,
        "chrf_pp": chrf,
        "comet22": comet,
        "metricx24": metricx,
    }


def _scores(*rows: dict) -> pl.LazyFrame:
    return pl.LazyFrame(list(rows))


def test_clean_drops_the_languages_nllb_got_a_wrong_code_for():
    rows = [_row(m, lang, "1", 50) for m in ("a", "b") for lang in ("fra_Latn", "cmn_Hani", "fry_Latn")]
    clean = tp.clean(_scores(*rows)).collect()
    assert clean["corpus_lang"].unique().to_list() == ["fra_Latn"]


def test_clean_drops_qwen38_rows_made_with_thinking_on():
    rows = [_row("a", "fra_Latn", "1", 50), _row("a", "fra_Latn", "2", 50)]
    rows += [
        _row(tp.THINKING_MODEL, "fra_Latn", "1", 10, version="3"),
        _row(tp.THINKING_MODEL, "fra_Latn", "2", 60),
    ]
    clean = tp.clean(_scores(*rows)).collect()
    assert clean.filter(pl.col("model") == tp.THINKING_MODEL)["segment_id"].to_list() == ["2"]
    assert sorted(clean["segment_id"].unique().to_list()) == ["2"]  # segment 1 is no longer common to all


def test_clean_counts_a_duplicated_row_once_and_keeps_only_common_segments():
    rows = [_row("a", "fra_Latn", "1", 50), _row("a", "fra_Latn", "1", 50), _row("a", "fra_Latn", "2", 40)]
    rows += [_row("b", "fra_Latn", "1", 70)]
    clean = tp.clean(_scores(*rows)).collect()
    assert clean.sort("model").select("model", "segment_id").rows() == [("a", "1"), ("b", "1")]


def test_points_average_per_language_then_over_languages():
    rows = [_row("a", "fra_Latn", str(i), 90) for i in range(9)] + [_row("a", "deu_Latn", "1", 10)]
    models = pl.DataFrame({"model": ["a"], "label": ["A"], "parameters": [5e9]})
    point = tp.points(tp.clean(_scores(*rows)), models).row(0, named=True)
    assert point["chrf_pp"] == pytest.approx(50)  # not 82, the mean over sentences
    assert point["parameters"] == 5e9


def test_points_ignore_languages_without_a_neural_score():
    rows = [_row("a", "fra_Latn", "1", 50, comet=0.9), _row("a", "yor_Latn", "1", 50, comet=None)]
    point = tp.points(
        tp.clean(_scores(*rows)), pl.DataFrame({"model": ["a"], "label": ["A"], "parameters": [1e9]})
    )
    assert point["comet22"].item() == pytest.approx(0.9)


def test_points_refuse_a_model_without_a_size():
    with pytest.raises(ValueError, match="b"):
        tp.points(
            tp.clean(_scores(_row("b", "fra_Latn", "1", 50))),
            pl.DataFrame({"model": ["a"], "label": ["A"], "parameters": [1.0]}),
        )


def test_the_frontier_follows_each_metric_direction():
    points = pl.DataFrame(
        {
            "model": ["small", "worse", "big"],
            "parameters": [1.0, 2.0, 3.0],
            "chrf_pp": [40.0, 30.0, 60.0],
            "metricx24": [5.0, 4.0, 6.0],
        }
    )
    assert tp.frontier(points, "chrf_pp")["model"].to_list() == ["small", "big"]
    assert tp.frontier(points, "metricx24")["model"].to_list() == ["small", "worse"]


def test_read_scores_names_each_row_by_its_model_folder_and_skips_empty_files(tmp_path: Path):
    folder = tmp_path / "scores" / "org-model" / "flores"
    folder.mkdir(parents=True)
    pl.DataFrame([_row("ignored", "fra_Latn", "1", 50)]).drop("model").write_parquet(
        folder / "flores-000.parquet"
    )
    pl.DataFrame().write_parquet(folder / "flores-001.parquet")
    scores = tp.read_scores(tmp_path / "scores").collect()
    assert scores["model"].to_list() == ["org-model"]


def test_every_benchmarked_model_has_a_size():
    models = tp.read_models()
    assert models.height == models["model"].n_unique() == 17
    assert set(models["model"]) >= {"nllb-200-3.3b", "gemma-4-31b-it", "qwen3.8-27b"}
