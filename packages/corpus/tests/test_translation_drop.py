import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from georeset import cli, hub, translation_drop
from georeset.label.text import sha256_text


def _rows(texts, flags):
    return pl.DataFrame(
        {"text_en": texts, "translation_flags": flags},
        schema={"text_en": pl.String, "translation_flags": pl.List(pl.String)},
    )


def test_a_key_goes_only_when_every_row_of_its_text_is_flagged():
    first = translation_drop.verdicts(
        _rows(["a", "b", "c", None], [["wrong_language"], ["truncated"], None, ["wrong_language"]])
    )
    second = translation_drop.verdicts(
        _rows(["a", "b", "d"], [["length_ratio_outlier"], ["wrong_language"], []])
    )
    found = translation_drop.dropped([first, second])
    assert found.name == "text_en_sha256"
    assert found.to_list() == [sha256_text("a")]
    assert translation_drop.dropped([]).to_list() == []


class Remote:
    ref = "refs/pr/4"

    def __init__(self, files):
        self.data = files

    def files(self, folder):
        return sorted(self.data)

    def read(self, path, columns):
        return self.data[path].select(columns)


class Api:
    def __init__(self):
        self.commits = []

    def create_commit(self, repo, operations, repo_type, revision, commit_message):
        self.commits.append(
            (
                revision,
                [
                    (op.path_in_repo, pq.read_table(op.path_or_fileobj).column("text_en_sha256").to_pylist())
                    for op in operations
                ],
            )
        )


def _vectors(keys):
    return pa.table(
        {"text_en_sha256": keys, "vector": pa.array([[1.0]] * len(keys), type=pa.list_(pa.float16(), 1))}
    )


def test_rewrite_uploads_only_the_files_holding_dropped_keys(tmp_path, monkeypatch):
    remote = Remote(
        {
            "embeddings_en/train-0.parquet": _vectors(["k1", "k2"]),
            "embeddings_en/train-1.parquet": _vectors(["k3"]),
            "embeddings_en/train-2.parquet": _vectors(["k4"]),
            "embeddings_en/train-3.parquet": _vectors(["k5", "k6"]),
        }
    )
    api = Api()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    assert translation_drop.rewrite(4, remote, pl.Series(["k1", "k4", "k6"]), tmp_path, limit=2) == 3
    assert api.commits == [
        ("refs/pr/4", [("embeddings_en/train-0.parquet", ["k2"]), ("embeddings_en/train-2.parquet", [])]),
        ("refs/pr/4", [("embeddings_en/train-3.parquet", ["k5"])]),
    ]
    assert not list(tmp_path.rglob("*.parquet"))


def test_commands_call_their_steps(tmp_path, monkeypatch):
    keys = tmp_path / "dropped.parquet"
    pl.DataFrame({"text_en_sha256": ["k"]}).write_parquet(keys)
    seen = []
    monkeypatch.setattr(
        translation_drop, "keys", lambda remote, out: seen.append((remote.repo, remote.ref, out)) or 3
    )
    runner = CliRunner()
    result = runner.invoke(cli.app, ["translation-drop-keys", "--revision", "v2.5", "--out", str(keys)])
    assert result.output == "3 keys to drop\n"
    monkeypatch.setattr(
        translation_drop,
        "rewrite",
        lambda pr, remote, keys, scratch: seen.append((pr, remote.ref, keys.to_list(), scratch)) or 2,
    )
    result = runner.invoke(
        cli.app,
        ["translation-drop-rewrite", "--pr", "8", "--keys", str(keys), "--scratch", str(tmp_path / "s")],
    )
    assert result.output == "2 files rewritten\n"
    assert seen == [
        (cli.REPO, "v2.5", keys),
        (8, "refs/pr/8", ["k"], tmp_path / "s"),
    ]


def test_keys_writes_the_keys_flagged_in_every_data_file(tmp_path):
    remote = Remote(
        {
            "data/a.parquet": _rows(["a", "b"], [["wrong_language"], ["wrong_language"]]).to_arrow(),
            "data/b.parquet": _rows(["a", "b"], [["length_ratio_outlier"], []]).to_arrow(),
        }
    )
    out = tmp_path / "dropped.parquet"
    assert translation_drop.keys(remote, out) == 1
    assert translation_drop.read_dropped(out).to_list() == [sha256_text("a")]


def test_no_part_drops_nothing_in_a_typed_column():
    found = translation_drop.dropped([])
    assert (found.name, found.dtype, found.len()) == (translation_drop.KEY, pl.String, 0)
