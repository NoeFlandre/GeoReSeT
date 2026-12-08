from pathlib import Path

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.quality_hub import _caption_parts


def test_caption_parts_reads_shards_nested_under_each_platform(tmp_path: Path) -> None:
    shard_folder = tmp_path / "captions" / "LFM3-VL-2B" / "flickr"
    shard_folder.mkdir(parents=True)
    pl.DataFrame({"platform": ["flickr"], "photo_id": [7], "caption": ["a red bench"]}).write_parquet(
        shard_folder / "part-0.parquet"
    )

    parts = list(_caption_parts(tmp_path, "lfm"))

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
