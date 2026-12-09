from pathlib import Path
from typing import Any, ClassVar

import pytest
from georeset_common.skeleton import missing_legends

from xx_to_en import card_build
from xx_to_en.cli import Project
from xx_to_en.languages import corpus_languages

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project():
    return Project(ROOT / "configs", ROOT / "data" / "benchmark_inventory.json")


def test_language_means_average_each_language(monkeypatch):
    records = [
        {"corpus_lang": "fra_Latn", "chrf_pp": 40.0},
        {"corpus_lang": "fra_Latn", "chrf_pp": 50.0},
    ]
    assert card_build._language_means(records) == {"fra_Latn": 45.0}


def test_metric_mean_skips_missing_values():
    records = [{"comet22": 0.8}, {"comet22": None}, {}]
    assert card_build._metric_mean(records, "comet22") == pytest.approx(0.8)
    assert card_build._metric_mean([{}], "comet22") is None


def test_failure_rate_is_the_share_of_rows_with_any_failure_flag():
    assert card_build._failure_rate([{"empty": True}, {}]) == 0.5


def test_overall_chrf_weights_languages_by_volume_and_is_zero_without_scores():
    means = {"fra_Latn": 40.0, "deu_Latn": 60.0}
    volumes = {"fra_Latn": 1, "deu_Latn": 3}
    common = {"fra_Latn", "deu_Latn"}
    assert card_build._overall_chrf(means, common, volumes) == pytest.approx(55.0)
    assert card_build._overall_chrf(means, set(), volumes) == 0.0


def test_winners_pick_the_best_model_per_language():
    per_language = {"a": {"fra_Latn": 40.0, "deu_Latn": 50.0}, "b": {"fra_Latn": 45.0, "deu_Latn": 30.0}}
    assert card_build._winners(per_language) == {"deu_Latn": ("a", 50.0), "fra_Latn": ("b", 45.0)}
    assert card_build._winners({}) == {}


def test_summarize_scores_each_model_over_the_languages_all_models_share(project):
    langs = sorted(corpus_languages(project.inventory.corpus_rows))[:2]
    records = [
        {"corpus_lang": lang, "chrf_pp": 40.0 + index, "comet22": 0.8, "metricx24": 2.0, "empty": False}
        for index, lang in enumerate(langs)
    ]
    summaries, winners, common_count = card_build.summarize(project, {"m1": records, "m2": records})
    assert {summary.model for summary in summaries} == {"m1", "m2"}
    assert all(summary.segments == 2 for summary in summaries)
    assert common_count == 2
    assert set(winners) == set(langs)


def test_summarize_of_nothing_is_empty(project):
    assert card_build.summarize(project, {}) == ([], {}, 0)


def test_score_rows_downloads_the_scores_once_and_groups_them_by_model(tmp_path, monkeypatch):
    for path in ("scores/m1/a/x.parquet", "scores/m1/b/y.parquet", "scores/m2/a/z.parquet"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(card_build, "snapshot_download", snapshot_download)
    read = []

    def read_table(path, columns):
        read.append(columns)
        return [{"file": path.name}]

    monkeypatch.setattr(card_build, "read_table", read_table)
    rows = card_build.score_rows()
    assert calls == [{"repo_id": card_build.REPO, "repo_type": "dataset", "allow_patterns": "scores/**"}]
    assert rows == {"m1": [{"file": "x.parquet"}, {"file": "y.parquet"}], "m2": [{"file": "z.parquet"}]}
    assert set(read) == {card_build.SCORE_COLUMNS}  # only what the card counts, never the texts


def test_mean_of_nothing_is_none():
    assert card_build.mean([]) is None
    assert card_build.mean([1.0, 3.0]) == 2.0


class FakeApi:
    """Records each commit: its operations and message."""

    commits: ClassVar[list[dict[str, Any]]] = []

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)


@pytest.fixture
def card_root(tmp_path, monkeypatch):
    """A repository root of the real configs, with two models scored on one language."""
    monkeypatch.setattr(card_build, "ROOT", tmp_path)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    (tmp_path / "data").symlink_to(ROOT / "data")
    record = {"corpus_lang": "fra_Latn", "chrf_pp": 70.0, "comet22": 0.9, "metricx24": 2.0}
    monkeypatch.setattr(
        card_build, "score_rows", lambda: {"gemma-4-31b-it": [record], "nllb-200-3.3b": [record]}
    )
    FakeApi.commits = []
    monkeypatch.setattr(card_build, "HfApi", FakeApi)
    return tmp_path


def test_run_writes_the_card_and_uploads_it_in_one_commit_unless_told_not_to(card_root):
    card_build.run(no_upload=True)
    card = (card_root / "docs" / "dataset_card.md").read_text(encoding="utf-8")
    assert missing_legends(card) == []  # every table and figure introduced and captioned, plots included
    assert FakeApi.commits == []
    card_build.run(no_upload=False)
    (commit,) = FakeApi.commits
    assert [op.path_in_repo for op in commit["operations"]][-1] == "README.md"
    assert len(commit["operations"]) > 1  # the plots ride in the same commit
    assert commit["repo_id"] == card_build.REPO


def test_run_refuses_a_card_that_leaves_the_frozen_structure(card_root, monkeypatch, tmp_path_factory):
    snapshot = tmp_path_factory.mktemp("skeleton") / "card.skeleton"
    snapshot.write_text("# llms-xx-to-en-translation\n## Roadmap\n", encoding="utf-8")
    monkeypatch.setattr(card_build, "SKELETON", snapshot)
    with pytest.raises(card_build.CardStructureError, match=r"\+## Results"):
        card_build.run(no_upload=False)
    assert FakeApi.commits == []


def test_run_refuses_a_card_with_a_table_or_figure_left_without_a_legend(card_root, monkeypatch):
    render = card_build.render
    monkeypatch.setattr(
        card_build,
        "render",
        lambda *a, **k: render(*a, **k).replace("*Table: the card's changes, by date.*", ""),
    )
    with pytest.raises(card_build.CardStructureError, match=r"no legend: \| Date \| Change \|"):
        card_build.run(no_upload=False)
    assert FakeApi.commits == []


def test_split_note_names_only_enabled_models_with_split_shards(project):
    note = card_build.split_note(project)
    assert "`nllb-200-3.3b`" in note
    assert "2 languages" in note
    assert "madlad400" not in note
