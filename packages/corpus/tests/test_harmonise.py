import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from georeset_common.layout import read_provenance

from georeset import harmonise
from georeset.label import attach
from georeset.publish import themes

COMMIT = "0123456789abcdef0123456789abcdef01234567"
MODELS = {
    attach.CURRENT: ("LiquidAI/LFM2.5-2.6B", "654f946"),
    attach.GEMMA: ("google/gemma-4-E4B-it", "4ecc2b1"),
}


def test_a_round_moves_to_its_alias_and_other_files_stay():
    assert harmonise.new_path(f"labels/{attach.CURRENT}/raw/train-00000-of-00070.parquet") == (
        "labels/lfm25/raw/train-00000-of-00070.parquet"
    )
    assert harmonise.new_path(f"labels/{attach.GEMMA}/agreement.json") == "labels/gemma4/agreement.json"
    assert harmonise.new_path("labels/rounds.json") == "labels/rounds.json"
    assert (
        harmonise.new_path("embeddings/train-00000-of-00198.parquet")
        == "embeddings/train-00000-of-00198.parquet"
    )


def test_round_models_split_the_pinned_model():
    rounds = {attach.GEMMA: {"config": {"model": "google/gemma-4-E4B-it@4ecc2b1"}}}
    assert harmonise.round_models(rounds) == {attach.GEMMA: ("google/gemma-4-E4B-it", "4ecc2b1")}


def test_vectors_name_the_encoder_and_labels_their_round():
    vectors = harmonise.footer("embeddings_en/train-00001-of-00177.parquet", MODELS, COMMIT)
    labels = harmonise.footer(f"labels/{attach.GEMMA}/decisions.parquet", MODELS, COMMIT)
    assert vectors is not None
    assert labels is not None
    vectors = read_provenance(vectors)
    assert vectors == {"model": themes.MODEL, "model_revision": themes.MODEL_REVISION, "code_commit": COMMIT}
    labels = read_provenance(labels)
    assert labels == {
        "model": "google/gemma-4-E4B-it",
        "model_revision": "4ecc2b1",
        "code_commit": COMMIT,
        "round": attach.GEMMA,
    }


def test_files_that_only_move_or_stay_get_no_footer():
    assert harmonise.footer(f"labels/{attach.GEMMA}/agreement.json", MODELS, COMMIT) is None
    assert harmonise.footer("data/website/fra_Latn/train-00000-of-00001.parquet", MODELS, COMMIT) is None
    assert harmonise.footer("polygons/shapes/train-00000-of-00014.parquet", MODELS, COMMIT) is None


def test_plan_keeps_only_files_that_change():
    sizes = {
        "data/website/fra_Latn/train-00000-of-00001.parquet": 5,
        "labels/rounds.json": 1,
        f"labels/{attach.GEMMA}/agreement.json": 2,
        "embeddings/train-00000-of-00001.parquet": 3,
    }
    moves = harmonise.plan(sizes, MODELS, COMMIT)
    assert [(m.old, m.new, m.footer is None) for m in moves] == [
        ("embeddings/train-00000-of-00001.parquet", "embeddings/train-00000-of-00001.parquet", False),
        (f"labels/{attach.GEMMA}/agreement.json", "labels/gemma4/agreement.json", True),
    ]


def _move(name: str, size: int, *, stamped: bool = True) -> harmonise.Move:
    return harmonise.Move(name, name, {b"model": b"m"} if stamped else None, size)


def test_batches_cap_the_bytes_to_rewrite_and_a_large_file_goes_alone():
    moves = [_move("a", 4), _move("b", 4), _move("c", 9), _move("d", 1, stamped=False), _move("e", 3)]
    assert [[m.old for m in batch] for batch in harmonise.batches(moves, limit=8)] == [
        ["a", "b"],
        ["c"],
        ["d", "e"],
    ]
    assert harmonise.batches([], limit=8) == []


def test_rewrite_adds_the_footer_and_keeps_rows_and_metadata(tmp_path):
    table = pa.table({"text_sha256": ["a", "b"], "vector": [[1.0, 2.0], [3.0, 4.0]]})
    table = table.replace_schema_metadata({b"huggingface": b"{}"})
    pq.write_table(table, tmp_path / "in.parquet")
    stamp = {b"model": b"m/x", b"code_commit": COMMIT.encode()}
    assert harmonise.rewrite(tmp_path / "in.parquet", tmp_path / "out" / "x.parquet", stamp) == 2
    back = pq.read_table(tmp_path / "out" / "x.parquet")
    assert back.equals(table)
    assert back.schema.metadata[b"huggingface"] == b"{}"
    assert back.schema.metadata[b"model"] == b"m/x"


def test_rewrite_refuses_a_file_that_comes_back_different(tmp_path, monkeypatch):
    pq.write_table(pa.table({"x": [1, 2]}), tmp_path / "in.parquet")
    read = pq.read_table

    def lossy(path, *args, **kwargs):
        table = read(path, *args, **kwargs)
        return table.slice(0, 1) if "out" in str(path) else table

    monkeypatch.setattr(harmonise.pq, "read_table", lossy)
    with pytest.raises(ValueError, match="differs from the release"):
        harmonise.rewrite(tmp_path / "in.parquet", tmp_path / "out.parquet", {b"model": b"m/x"})


def test_operations_add_rewritten_copy_moved_and_delete_old_paths(tmp_path):
    old = f"labels/{attach.GEMMA}/decisions.parquet"
    batch = [
        harmonise.Move(old, "labels/gemma4/decisions.parquet", {b"model": b"m"}, 1),
        harmonise.Move(f"labels/{attach.GEMMA}/agreement.json", "labels/gemma4/agreement.json", None, 1),
        harmonise.Move("embeddings/a.parquet", "embeddings/a.parquet", {b"model": b"m"}, 1),
    ]
    (tmp_path / "d").write_bytes(b"d")
    (tmp_path / "a").write_bytes(b"a")
    written = {"labels/gemma4/decisions.parquet": tmp_path / "d", "embeddings/a.parquet": tmp_path / "a"}
    ops = harmonise.operations(batch, written)
    kinds = [(type(op).__name__, op.path_in_repo) for op in ops]
    assert kinds == [
        ("CommitOperationAdd", "labels/gemma4/decisions.parquet"),
        ("CommitOperationAdd", "embeddings/a.parquet"),
        ("CommitOperationCopy", "labels/gemma4/agreement.json"),
        ("CommitOperationDelete", old),
        ("CommitOperationDelete", f"labels/{attach.GEMMA}/agreement.json"),
    ]
