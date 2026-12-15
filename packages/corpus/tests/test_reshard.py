import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pampa_corpus import reshard

FOOTER = {b"model": b"m", b"round": b"r"}


def _write(path, start, stop, footer=FOOTER, row_group_size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {"text_sha256": [f"{i:04d}" for i in range(start, stop)], "raw_output": ["x" * 50] * (stop - start)}
    )
    pq.write_table(table.replace_schema_metadata(footer), path, row_group_size=row_group_size)
    return path


def _groups(path):
    meta = pq.ParquetFile(path).metadata
    return [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]


def test_plan_sizes_row_groups_by_uncompressed_bytes_and_files_by_file_bytes(tmp_path):
    paths = [_write(tmp_path / "a.parquet", 0, 60), _write(tmp_path / "b.parquet", 60, 100)]
    raw = sum(pq.ParquetFile(p).metadata.row_group(0).total_byte_size for p in paths)
    size = sum(p.stat().st_size for p in paths)
    assert reshard.plan(paths, target_bytes=size // 2, group_bytes=raw // 4 + 1) == (
        25,
        2,
    )  # 4 groups, 2 files
    assert reshard.plan(paths, target_bytes=size * 9, group_bytes=raw * 9) == (100, 1)  # never fewer than 1


def test_reshard_keeps_every_row_in_order_with_its_footer(tmp_path):
    src = tmp_path / "src"
    paths = [
        _write(src / "train-00000-of-00002.parquet", 0, 7),
        _write(src / "train-00001-of-00002.parquet", 7, 10),
    ]
    written = reshard.reshard(paths, tmp_path / "out", target_bytes=1, group_bytes=1)
    assert [p.name for p in written] == [f"train-{i:05d}-of-00010.parquet" for i in range(10)]
    whole = pa.concat_tables(pq.read_table(p) for p in written)
    assert whole.equals(pa.concat_tables(pq.read_table(p) for p in paths), check_metadata=True)
    assert all(pq.ParquetFile(p).metadata.row_group(0).column(0).has_offset_index for p in written)


def test_reshard_cuts_exact_row_groups_across_source_files(tmp_path, monkeypatch):
    monkeypatch.setattr(reshard, "plan", lambda paths, target_bytes, group_bytes: (4, 2))
    paths = [_write(tmp_path / "a.parquet", 0, 7, row_group_size=3), _write(tmp_path / "b.parquet", 7, 19)]
    written = reshard.reshard(paths, tmp_path / "out", target_bytes=1, group_bytes=1)
    assert [_groups(p) for p in written] == [[4, 4], [4, 4], [3]]


def test_reshard_refuses_sources_with_different_footers(tmp_path):
    paths = [
        _write(tmp_path / "a.parquet", 0, 2),
        _write(tmp_path / "b.parquet", 2, 4, footer={b"model": b"other"}),
    ]
    with pytest.raises(ValueError, match=r"^b\.parquet: another schema or footer than a\.parquet$"):
        reshard.reshard(paths, tmp_path / "out", target_bytes=1, group_bytes=1)


def test_reshard_refuses_shards_that_differ_from_their_source(tmp_path, monkeypatch):
    paths = [_write(tmp_path / "a.parquet", 0, 5)]
    monkeypatch.setattr(reshard, "same_rows", lambda *args: False)
    with pytest.raises(ValueError, match=r"^the new shards differ from their source$"):
        reshard.reshard(paths, tmp_path / "out", target_bytes=10**9, group_bytes=10**9)


def test_run_commits_the_resharded_folder_to_the_pull_request(tmp_path, monkeypatch):
    remote = ["labels/x/raw/train-00000-of-00002.parquet", "labels/x/raw/train-00001-of-00002.parquet"]
    monkeypatch.setattr(reshard.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(
        reshard.hub, "list_files", lambda repo, rev: frozenset([*remote, "labels/x/decisions.parquet"])
    )

    def snapshot(repo, rev, dest, patterns):
        assert (repo, rev, patterns) == ("me/data", "abc", remote)
        _write(dest / remote[0], 0, 6)
        _write(dest / remote[1], 6, 9)
        return dest

    monkeypatch.setattr(reshard.hub, "snapshot", snapshot)
    commits, said = [], []
    monkeypatch.setattr(reshard.hub, "commit_to_pr", lambda *args: commits.append(args))
    monkeypatch.setattr(reshard, "say", lambda *parts: said.append(parts))
    names = reshard.run(
        "me/data", "labels/x/raw", tmp_path, pr=37, target_bytes=10**9, group_bytes=64 * 10**6
    )
    assert names == ["train-00000-of-00001.parquet"]
    ((repo, pr, operations, message),) = commits
    assert (repo, pr) == ("me/data", 37)
    assert message == "labels/x/raw: 2 files into 1 of about 1000 MB, row groups of about 64 MB"
    assert [(type(op).__name__, op.path_in_repo) for op in operations] == [
        ("CommitOperationAdd", "labels/x/raw/train-00000-of-00001.parquet"),
        *(("CommitOperationDelete", path) for path in remote),
    ]
    assert said == [("resharded labels/x/raw of me/data at abc: 2 files into 1",)]


def test_run_never_commits_a_folder_that_breaks_its_contracts(tmp_path, monkeypatch):
    remote = ["embeddings/a.parquet", "embeddings/b.parquet"]
    monkeypatch.setattr(reshard.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(reshard.hub, "list_files", lambda repo, rev: frozenset(remote))

    def snapshot(repo, rev, dest, patterns):
        for path in remote:
            dest.joinpath(path).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"id": ["1"]}), dest / path)  # id 1 twice
        return dest

    monkeypatch.setattr(reshard.hub, "snapshot", snapshot)
    monkeypatch.setattr(reshard.hub, "commit_to_pr", lambda *args: pytest.fail("committed"))
    with pytest.raises(reshard.contracts.ContractError):
        reshard.run("me/data", "embeddings", tmp_path, pr=1, target_bytes=10**9, group_bytes=10**9)


def test_run_refuses_a_folder_without_parquet_files(tmp_path, monkeypatch):
    monkeypatch.setattr(reshard.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(reshard.hub, "list_files", lambda repo, rev: frozenset({"x.md"}))
    with pytest.raises(ValueError, match=r"^me/data has no Parquet file in labels/x/raw$"):
        reshard.run("me/data", "labels/x/raw", tmp_path, pr=1, target_bytes=1, group_bytes=1)
