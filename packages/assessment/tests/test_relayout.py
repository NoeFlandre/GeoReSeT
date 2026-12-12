"""The one-off move of each pool folder to one subfolder per method, and of the root figures."""

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

from georeset_corpus_assessment.relayout import new_path, operations, text

POOL = "eunis/sentences/yes/lfm25"
PHOTOS = "worldcover/photos/gemma4"


def test_each_pool_file_moves_to_its_method_folder() -> None:
    assert [
        new_path(f"{POOL}/{path}")
        for path in (
            "predictions.parquet",
            "metrics.parquet",
            "languages.parquet",
            "knn_geo/gap.parquet",
            "knn_places_geo/summary.json",
            "breakdown/by_source.parquet",
            "filters/rerun.parquet",
            "shared/metrics.parquet",
        )
    ] == [
        f"{POOL}/llm/predictions.parquet",
        f"{POOL}/llm/metrics.parquet",
        f"{POOL}/llm/languages.parquet",
        f"{POOL}/location/gap.parquet",
        f"{POOL}/location_places/summary.json",
        f"{POOL}/analyses/breakdown/by_source.parquet",
        f"{POOL}/analyses/filters/rerun.parquet",
        f"{POOL}/analyses/shared/metrics.parquet",
    ]
    assert new_path(f"{PHOTOS}/landscape/classes.parquet") == f"{PHOTOS}/analyses/landscape/classes.parquet"


def test_files_already_in_place_stay() -> None:
    kept = [
        f"{POOL}/README.md",
        f"{POOL}/summary.json",
        f"{POOL}/knn/metrics.parquet",
        f"{POOL}/knn_places/predictions.parquet",
        f"{POOL}/assets/worldmap.png",
        f"{POOL}/llm/metrics.parquet",
        "README.md",
        "assets/pipeline.png",
        "quality/summary.csv",
        "stac/collection.json",
    ]
    assert [new_path(path) for path in kept] == kept


def test_the_root_figures_move_under_assets() -> None:
    assert new_path("assets/landscape.png") == "assets/landscape/scores.png"
    assert new_path("assets/landscape_classes.png") == "assets/landscape/classes.png"
    assert new_path("quality/corpus_length.png") == "assets/quality/corpus_length.png"


def test_cards_name_the_new_paths_once() -> None:
    card = (
        "Every k is in each folder's `knn_geo/` and `knn_places_geo/`; all in `languages.parquet`. "
        "See `eunis/sentences/*/*/filters/rerun.parquet` and `shared/metrics.parquet`, "
        "beside ![chart](assets/landscape/scores.png).\n\n"
        "Files: `knn/predictions.parquet` (classes per test sentence and k).\n\n"
        "Scores on 1,000 texts are in `metrics.parquet`; all in each folder's `languages.parquet`. "
        "The location tests hold `predictions.parquet`, `metrics.parquet` and `gap.parquet`.\n\n## Next\n"
    )

    moved = text(card)

    assert moved == (
        "Every k is in each folder's `location/` and `location_places/`; all in `llm/languages.parquet`. "
        "See `eunis/sentences/*/*/analyses/filters/rerun.parquet` and `analyses/shared/metrics.parquet`, "
        "beside ![chart](assets/landscape/scores.png).\n\n"
        "Scores on 1,000 texts are in `llm/metrics.parquet`; all in each folder's `llm/languages.parquet`. "
        "The location tests hold `predictions.parquet`, `metrics.parquet` and `gap.parquet`.\n\n## Next\n"
    )
    assert text(moved) == moved


def test_one_commit_copies_deletes_drops_and_rewrites_the_cards() -> None:
    files = [
        "README.md",
        f"{POOL}/README.md",
        f"{POOL}/predictions.parquet",
        f"{POOL}/knn/metrics.parquet",
        "assets/landscape_examples.jpg",
    ]
    cards = {"README.md": "Scores are all in `languages.parquet`.\n", f"{POOL}/README.md": "Nothing moved.\n"}

    commit = operations(files, cards.__getitem__)

    assert [(type(op).__name__, op.path_in_repo) for op in commit] == [
        ("CommitOperationCopy", f"{POOL}/llm/predictions.parquet"),
        ("CommitOperationDelete", f"{POOL}/predictions.parquet"),
        ("CommitOperationDelete", "assets/landscape_examples.jpg"),
        ("CommitOperationAdd", "README.md"),
    ]
    copy, _, _, card = commit
    assert isinstance(copy, CommitOperationCopy)
    assert copy.src_path_in_repo == f"{POOL}/predictions.parquet"
    assert isinstance(card, CommitOperationAdd)
    assert card.path_or_fileobj == b"Scores are all in `llm/languages.parquet`.\n"
    assert all(
        isinstance(op, (CommitOperationCopy, CommitOperationDelete, CommitOperationAdd)) for op in commit
    )
