import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from georeset import regroup

FOOTER = {b"model": b"m", b"model_revision": b"r", b"code_commit": b"c"}


def _write(path, start, stop):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [str(i) for i in range(start, stop)]
    vectors = pa.array([[float(i), 0.5] for i in range(start, stop)], pa.list_(pa.float16()))
    table = pa.table({"text_sha256": keys, "vector": vectors}).replace_schema_metadata(FOOTER)
    pq.write_table(table, path)  # one row group, no page index: what the Hub viewer cannot read
    return path


def test_regroup_file_keeps_rows_order_schema_and_footer(tmp_path, monkeypatch):
    monkeypatch.setattr(regroup, "VECTOR_ROW_GROUP", 2)
    src = _write(tmp_path / "in" / "train-00000-of-00001.parquet", 0, 5)
    out = regroup.regroup_file(src, tmp_path / "out")
    assert out == tmp_path / "out" / "train-00000-of-00001.parquet"
    meta = pq.ParquetFile(out).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [2, 2, 1]
    assert meta.row_group(0).column(1).has_offset_index
    assert pq.read_table(out).equals(pq.read_table(src), check_metadata=True)


@pytest.mark.parametrize(
    "copy",
    [
        lambda path: _write(path, 1, 4),  # other rows
        lambda path: _write(path, 0, 2),  # fewer rows
        lambda path: pq.write_table(
            pq.read_table(_write(path, 0, 3)).replace_schema_metadata(), path
        ),  # no footer
    ],
    ids=["rows", "count", "footer"],
)
def test_regroup_file_refuses_a_copy_that_differs(tmp_path, monkeypatch, copy):
    src = _write(tmp_path / "in" / "a.parquet", 0, 3)
    monkeypatch.setattr(regroup, "write_table", lambda table, path, **_: copy(path) or path)
    with pytest.raises(ValueError, match=r"^a\.parquet: the rewritten file differs from its source$"):
        regroup.regroup_file(src, tmp_path / "out")


def test_run_commits_the_regrouped_folder_of_pinned_main_to_the_pull_request(tmp_path, monkeypatch):
    remote = ["embeddings/train-00000-of-00002.parquet", "embeddings/train-00001-of-00002.parquet", "x.md"]
    monkeypatch.setattr(regroup.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(regroup.hub, "list_files", lambda repo, rev: frozenset(remote))

    def snapshot(repo, rev, dest, patterns):
        assert (repo, rev, patterns) == ("me/data", "abc", remote[:2])
        _write(dest / remote[0], 0, 3)
        _write(dest / remote[1], 3, 5)
        return dest

    monkeypatch.setattr(regroup.hub, "snapshot", snapshot)
    said = []
    monkeypatch.setattr(regroup, "say", lambda *parts: said.append(parts))
    commits = []
    monkeypatch.setattr(regroup.hub, "add_to_pr", lambda *args: commits.append(args))
    names = regroup.run("me/data", "embeddings", tmp_path, pr=7)
    assert names == ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
    ((repo, pr, files, message),) = commits
    assert (repo, pr) == ("me/data", 7)
    assert files == {name: tmp_path / "out" / name for name in remote[:2]}
    assert (
        message
        == f"embeddings: row groups of {regroup.VECTOR_ROW_GROUP:,} rows and a page index, for the Hub viewer"
    )
    assert said == [("regrouped 2 files of embeddings of me/data at abc",)]


def test_run_refuses_a_folder_without_parquet_files(tmp_path, monkeypatch):
    monkeypatch.setattr(regroup.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(regroup.hub, "list_files", lambda repo, rev: frozenset({"x.md"}))
    with pytest.raises(ValueError, match=r"^me/data has no Parquet file in embeddings$"):
        regroup.run("me/data", "embeddings", tmp_path, pr=7)
