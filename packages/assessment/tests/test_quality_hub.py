from pathlib import Path
from typing import cast

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment import quality_hub, settings
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.quality import CELLS, METRICS, stratified_head
from georeset_corpus_assessment.quality_figures import FIGURES
from georeset_corpus_assessment.quality_hub import (
    TEXT_COLUMNS,
    _caption_parts,
    _corpus_parts,
    _sample,
    card_operations,
    report_scores,
    score_dataset,
)
from support import FakeLanguageIdentifier


def test_caption_parts_reads_shards_nested_under_each_platform(tmp_path: Path) -> None:
    shard_folder = tmp_path / "captions" / "LFM3-VL-2B" / "flickr"
    shard_folder.mkdir(parents=True)
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": [7],
            "caption": ["a red bench"],
            "model": ["LiquidAI/LFM3-VL-2B"],
        }
    ).write_parquet(shard_folder / "part-0.parquet")

    parts = list(_caption_parts(tmp_path, "lfm3_vl"))

    assert [part.to_dicts() for part in parts] == [
        [
            {
                "id": "flickr/7",
                "text": "a red bench",
                "language": settings.CAPTION_LANGUAGE,
                "source": "flickr",
            }
        ]
    ]


def test_caption_parts_refuse_captions_of_another_model(tmp_path: Path) -> None:
    shard_folder = tmp_path / "captions" / "LFM3-VL-2B" / "flickr"
    shard_folder.mkdir(parents=True)
    pl.DataFrame(
        {"platform": ["flickr"], "photo_id": [7], "caption": ["a red bench"], "model": ["LiquidAI/LFM4-VL"]}
    ).write_parquet(shard_folder / "part-0.parquet")

    with pytest.raises(ValueError, match="LiquidAI/LFM4-VL"):
        list(_caption_parts(tmp_path, "lfm3_vl"))


def _write(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _sentences(ids: list[str], texts: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ids,
            "text": texts,
            "language": ["eng_Latn"] * len(ids),
            "source": ["wikipedia"] * len(ids),
            "x": 0,
        }
    )


def test_corpus_parts_reads_every_file_in_order_and_drops_empty_texts(tmp_path: Path) -> None:
    _write(tmp_path / "data" / "b" / "part.parquet", _sentences(["b1"], ["two"]))
    _write(tmp_path / "data" / "a.parquet", _sentences(["a1", "a2"], ["one", None]))

    parts = list(_corpus_parts(tmp_path))

    assert [part.columns for part in parts] == [list(TEXT_COLUMNS)] * 2
    assert [part["id"].to_list() for part in parts] == [["a1"], ["b1"]]


def test_sample_keeps_the_stratified_head_over_all_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "QUALITY_SAMPLE_SIZE", 2)
    parts = [
        _sentences(["a", "b"], ["x", "y"]).drop("x"),
        _sentences(["c", "d"], ["z", "w"]).drop("x"),
    ]
    everything = pl.concat(parts)

    kept = _sample(iter(parts))

    assert kept.sort("id").equals(stratified_head(everything, CELLS, 2, settings.SEED).sort("id"))


def test_sample_refuses_no_parts() -> None:
    with pytest.raises(ValueError, match="no texts to sample"):
        _sample(iter([]))


@pytest.mark.parametrize(
    ("dataset", "pattern", "shard"),
    [
        ("corpus", "data/**/*.parquet", Path("data/part.parquet")),
        (
            "captions-lfm3_vl",
            "captions/LFM3-VL-2B/*.parquet",
            Path("captions/LFM3-VL-2B/flickr/part.parquet"),
        ),
    ],
)
def test_score_dataset_scores_the_sample_of_the_pinned_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, pattern: str, shard: Path
) -> None:
    hub_root = tmp_path / "hub"
    if dataset == "corpus":
        _write(hub_root / shard, _sentences(["s1"], ["A bench by the lake."]))
    else:
        model = CAPTIONERS[dataset.removeprefix("captions-")][1]
        captions = {"platform": ["flickr"], "photo_id": [7], "caption": ["A bench."], "model": [model]}
        _write(hub_root / shard, pl.DataFrame(captions))
    fetched: list[str] = []

    def download(_repo: str, _revision: str, wanted: str) -> Path:
        fetched.append(wanted)
        return hub_root

    monkeypatch.setattr(quality_hub, "_download", download)
    monkeypatch.setattr(quality_hub, "_language_identifier", FakeLanguageIdentifier)

    path = score_dataset(dataset, tmp_path / "out")

    scores = pl.read_parquet(path)
    assert fetched == [pattern]
    assert path == tmp_path / "out" / f"scores-{dataset}.parquet"
    assert scores["dataset"].to_list() == [dataset]
    assert "text" not in scores.columns
    assert set(METRICS) <= set(scores.columns)


def test_report_scores_summarises_every_scores_file(tmp_path: Path) -> None:
    rows = {
        "source": ["wikipedia"],
        "language": ["eng_Latn"],
        "words": [10],
        "sentences": [1],
        "mtld": [40.0],
        "duplicate_trigram_fraction": [0.0],
        "language_confidence": [0.9],
    }
    for dataset in ("corpus", "captions-gemma4"):
        _write(
            tmp_path / "scores" / f"scores-{dataset}.parquet", pl.DataFrame({"dataset": [dataset], **rows})
        )

    paths = report_scores(tmp_path / "scores", tmp_path / "report")

    assert [path.name for path in paths] == ["summary.csv", *FIGURES]
    assert set(pl.read_csv(paths[0])["dataset"].to_list()) == {"corpus", "captions-gemma4"}


def test_card_operations_splice_the_section_upload_the_report_and_drop_stale_files(tmp_path: Path) -> None:
    for name in FIGURES:
        (tmp_path / name).write_bytes(b"png")
    pl.DataFrame(
        {
            "dataset": "corpus",
            "dimension": "source",
            "group": "wikipedia",
            "metric": list(METRICS),
            "n": 1,
            "median": 1.0,
            "q25": 0.0,
            "q75": 2.0,
        }
    ).write_csv(tmp_path / "summary.csv")

    operations = card_operations(
        "## Pending\n\n## Limitations\n", tmp_path, ["quality/old.png", "data/x.parquet"]
    )

    card, *rest = operations
    assert isinstance(card, CommitOperationAdd)
    assert card.path_in_repo == "README.md"
    assert b"## Text quality" in cast("bytes", card.path_or_fileobj)
    assert [op.path_in_repo for op in rest] == [
        "quality/summary.csv",
        *(f"assets/quality/{name}" for name in FIGURES),
        "quality/old.png",
    ]
    assert isinstance(rest[-1], CommitOperationDelete)
