"""Hub downloads go through ``georeset_corpus_assessment.retry``: transient failures are waited out."""

from types import SimpleNamespace

import pytest

from georeset_corpus_assessment import hub


class HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.response = SimpleNamespace(status_code=status, headers={})


def test_snapshot_downloads_the_matching_files_of_a_dataset_once(monkeypatch, tmp_path) -> None:
    calls = []

    def snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    assert hub.snapshot("me/d", ["a/*"], revision="abc", local_dir=tmp_path, max_workers=4) == tmp_path
    assert calls == [
        (
            "me/d",
            {
                "repo_type": "dataset",
                "revision": "abc",
                "allow_patterns": ["a/*"],
                "local_dir": tmp_path,
                "max_workers": 4,
            },
        )
    ]


def test_download_fetches_one_file_into_the_cache(monkeypatch, tmp_path) -> None:
    calls = []

    def hf_hub_download(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", hf_hub_download)
    assert hub.download("me/m", "model.bin", revision="r1", repo_type="model") == tmp_path / "model.bin"
    assert calls == [("me/m", "model.bin", {"repo_type": "model", "revision": "r1"})]


def test_snapshot_waits_out_a_rate_limit_and_a_server_error(monkeypatch, tmp_path) -> None:
    errors = [HttpError(429), HttpError(502)]
    waits: list[float] = []

    def snapshot_download(repo, **kwargs):
        if errors:
            raise errors.pop(0)
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(hub.retry.time, "sleep", waits.append)
    assert hub.snapshot("me/d", ["a/*"]) == tmp_path
    assert waits == [1.0, 2.0]


def test_download_raises_a_missing_file_at_once(monkeypatch) -> None:
    calls = []

    def hf_hub_download(repo, filename, **kwargs):
        calls.append(filename)
        raise HttpError(404)

    monkeypatch.setattr(hub, "hf_hub_download", hf_hub_download)
    with pytest.raises(HttpError):
        hub.download("me/d", "missing.parquet")
    assert calls == ["missing.parquet"]
