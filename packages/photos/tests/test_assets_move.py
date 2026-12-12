"""The one-off move of the card's figures to one folder per kind of figure."""

from georeset_photos import layout
from georeset_photos.assets_move import moves, reports

FLAT = [
    "assets/pipeline.png",
    "assets/photos_counts_flickr.png",
    "assets/photos_pca_wildlife_insights.png",
    "assets/captions_gemma4_pca_mapillary.png",
    "assets/captions_lfm3_vl_pca_snapshotusa.png",
    "assets/captions_lfm3_vl_pca_snapshotusa.json",
    "assets/scores_landscape_iwildcam.jpg",
    "assets/caption_similarity_histogram.png",
    "assets/caption_similarity_map.png",
    "data/flickr/shard-00000.parquet",
]


def test_every_flat_figure_moves_to_its_kind_folder_and_the_pipeline_stays() -> None:
    assert moves(FLAT) == [
        ("assets/photos_counts_flickr.png", "assets/maps/photo_counts/flickr.png"),
        ("assets/photos_pca_wildlife_insights.png", "assets/maps/photo_pca/wildlife_insights.png"),
        ("assets/captions_gemma4_pca_mapillary.png", "assets/maps/caption_pca/gemma4/mapillary.png"),
        ("assets/captions_lfm3_vl_pca_snapshotusa.png", "assets/maps/caption_pca/lfm3_vl/snapshotusa.png"),
        ("assets/scores_landscape_iwildcam.jpg", "assets/mosaics/iwildcam.jpg"),
        ("assets/caption_similarity_histogram.png", "assets/charts/caption_similarity.png"),
        ("assets/caption_similarity_map.png", "assets/maps/caption_similarity.png"),
    ]


def test_the_caption_pca_reports_are_deleted() -> None:
    assert reports(FLAT) == ["assets/captions_lfm3_vl_pca_snapshotusa.json"]


def test_every_figure_path_is_under_one_kind_folder_of_assets() -> None:
    figures = (
        layout.PHOTO_COUNTS,
        layout.PHOTO_PCA,
        layout.CAPTION_PCA,
        layout.LANDSCAPE_MOSAIC,
        layout.CAPTION_AGREEMENT_HISTOGRAM,
        layout.CAPTION_AGREEMENT_MAP,
    )
    assert {path.split("/")[1] for path in figures} == {"maps", "mosaics", "charts"}
    assert all(path.startswith("assets/") for path in (*figures, layout.HERO))
