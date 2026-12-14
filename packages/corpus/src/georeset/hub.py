"""The Hugging Face Hub I/O layer: every read and write of the code goes through it.

Reads pin a revision and download each file once; reads and writes are retried while the Hub's failure
is transient (``georeset_common.retry``).
"""

import contextlib
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import NewType, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from georeset_common import retry
from georeset_common.log import say
from huggingface_hub import (
    CommitOperation,
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
    SpaceHardware,
    hf_hub_download,
    snapshot_download,
)
from huggingface_hub.errors import EntryNotFoundError

from georeset import contracts

# The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job. A download
# makes two requests (a HEAD and a GET), so 2.5 downloads a second keeps a process at 5 requests a second.
DOWNLOADS_PER_SECOND = 2.5
# A commit of a Hub repo (40 hex digits), pinned for a whole run: never a branch or a tag, which move.
Revision = NewType("Revision", str)
CACHE = Path("/tmp/georeset-hub")  # noqa: S108  node-local: each file of a revision is downloaded once per node


def revision(repo: str) -> Revision:
    """Current commit of a dataset repo, pinned for the whole run."""
    return Revision(str(HfApi().dataset_info(repo).sha))


def revision_of(repo: str, ref: str) -> Revision:
    """The commit a tag or branch of a dataset repo points to."""
    return Revision(str(HfApi().dataset_info(repo, revision=ref).sha))


def pull_request_revision(repo: str, pr: int) -> Revision:
    """The head commit of pull request ``pr`` of the dataset ``repo``."""
    return revision_of(repo, f"refs/pr/{pr}")


def list_files(repo: str, rev: Revision) -> frozenset[str]:
    """Every file path of the dataset ``repo`` at ``rev``."""
    return frozenset(HfApi().list_repo_files(repo, repo_type="dataset", revision=rev))


def download(
    repo: str, path: str, rev: str | None = None, dest: Path | None = None, repo_type: str = "dataset"
) -> Path:
    """Download one file of ``repo`` at ``rev`` (default: main) and return its local path.

    The file goes to ``dest``, or to the Hub cache, where a second call finds it without downloading.
    """
    return Path(hf_hub_download(repo, path, repo_type=repo_type, revision=rev, local_dir=dest))


def snapshot(repo: str, rev: Revision, dest: Path, patterns: list[str]) -> Path:
    """Download the files of ``repo`` at ``rev`` matching ``patterns`` into ``dest``."""
    return Path(
        snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dest, allow_patterns=patterns)
    )


def parquet_files(files: Iterable[str], folder: str) -> list[str]:
    """The Parquet files directly in ``folder``, sorted by name."""
    return sorted(f for f in files if f.rpartition("/")[0] == folder and f.endswith(".parquet"))


def download_folder(repo: str, folder: str, dest: Path) -> tuple[Revision, list[str], Path]:
    """The current revision of ``repo``, the Parquet files of ``folder`` there, and ``dest`` holding them."""
    rev = revision(repo)
    old = parquet_files(list_files(repo, rev), folder)
    if not old:
        raise ValueError(f"{repo} has no Parquet file in {folder}")
    return rev, old, snapshot(repo, rev, dest, old)


EXTRA_UNITS = (
    "labels", "polygons", "embeddings", "embeddings_en", "assets", "stac",
)  # fmt: skip


ROOT_FILES = ("README.md", "CITATION.cff")  # the card and its citation, committed together after the data


def upload_units(folder: Path) -> list[str]:
    """Commit units: each data source, labels, polygons, vectors, assets, STAC; then the card and citation."""
    dirs = [*sorted(folder.glob("data/*")), *(folder / unit for unit in EXTRA_UNITS)]
    return [str(d.relative_to(folder)) for d in dirs if d.is_dir()]


def publish(folder: Path, repo_id: str, *, private: bool = False) -> str:
    """Create the dataset repo if needed and upload ``folder``, one commit per unit.

    Re-running is cheap: content already on the Hub is deduplicated and not re-sent. A release that breaks its
    data contracts raises ``contracts.ContractError`` before anything is sent.
    """
    contracts.enforce(folder)
    api = HfApi()
    url = api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    _upload(api, folder, repo_id, None)
    return str(url)


def _upload(api: HfApi, folder: Path, repo_id: str, revision: str | None) -> None:
    """One commit per unit of ``folder``, then the card and its citation, on ``revision`` (default: main).

    A unit replaces what the Hub holds under its name, except ``labels``: each labelling round is kept, so
    publishing a release never removes a round that is already there.
    """
    units = upload_units(folder)
    for done, unit in enumerate(units, start=1):
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=folder / unit,
            path_in_repo=unit,
            delete_patterns=None if unit == "labels" else "*",
            commit_message=f"Upload {unit}",
            revision=revision,
        )
        say(f"committed {unit} to {repo_id} ({done}/{len(units)})")
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=[CommitOperationAdd(name, folder / name) for name in ROOT_FILES],
        commit_message="Update dataset card and citation",
        revision=revision,
    )
    say(f"committed the card and its citation to {repo_id}")


BYTECODE = ["**/__pycache__/**", "*.pyc"]  # left by a Space's tests, never uploaded


def publish_space(app: Path, space: str, files: Sequence[str]) -> str:
    """Upload the ``files`` (glob patterns) of ``app`` to the ZeroGPU Gradio Space ``space``, made if missing.

    A file of an earlier upload that matches ``files`` and is no longer in ``app`` is deleted, and bytecode is
    never sent. The Space's ``data`` folder, from before its data had a dataset of its own, is dropped when
    it is still there. Returns the commit's URL.
    """
    api = HfApi()
    api.create_repo(
        space, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True
    )
    with contextlib.suppress(EntryNotFoundError):  # nothing to drop: the Space never had data
        api.delete_folder("data", repo_id=space, repo_type="space", commit_message="Data moved")
    info = api.upload_folder(
        folder_path=app,
        repo_id=space,
        repo_type="space",
        allow_patterns=list(files),
        delete_patterns=list(files),
        ignore_patterns=BYTECODE,
        commit_message="App",
    )
    return str(info.commit_url)


def publish_snapshot(
    folder: Path,
    repo_id: str,
    message: str,
    *,
    replaces: Sequence[str],
    path_in_repo: str = "",
    per_file: bool = False,
    pr: bool = False,
) -> str:
    """Upload ``folder`` to the dataset ``repo_id``, created if missing, in one commit; returns its URL.

    With ``pr``, the commit opens a pull request, for the dataset's owner to review and merge, and its URL
    is returned instead.

    One commit costs a few requests, not one per file. ``path_in_repo`` puts the files in that folder of the
    repo. Files of that folder that match ``replaces`` and are not in ``folder`` are deleted. A folder that
    breaks its data contracts (each file a table of its own with ``per_file``) raises
    ``contracts.ContractError`` before anything is sent.
    """
    contracts.enforce(folder, per_file=per_file)
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    info = api.upload_folder(
        folder_path=folder,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        delete_patterns=list(replaces),
        create_pr=pr,
    )
    return str(info.pr_url if pr else info.commit_url)


def propose(folder: Path, repo_id: str, title: str, drop: Iterable[str] = ()) -> str:
    """Upload ``folder`` to a new pull request of the dataset repo, for review; returns its URL.

    ``drop``: names in ``folder`` deleted first, so the pull request leaves them out (the release's own). What
    is left must keep its data contracts (``contracts.enforce``), or no pull request is opened.
    """
    for name in drop:
        _delete(folder / name)
    contracts.enforce(folder)
    api = HfApi()
    pr = api.create_pull_request(repo_id, title=title, repo_type="dataset")
    _upload(api, folder, repo_id, pr.git_reference)
    return str(pr.url)


def _delete(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def release(repo_id: str, number: int, tag_name: str) -> None:
    """Merge pull request ``number`` and tag the merged commit ``tag_name``, a release.

    Tags are never moved, so a name already taken stops the release before anything is merged. The Hub opens
    pull requests as drafts, which cannot be merged: a draft is opened first; an open one is merged as it is.
    """
    api = HfApi()
    if tag_name in {tag.name for tag in api.list_repo_refs(repo_id, repo_type="dataset").tags}:
        raise ValueError(f"{repo_id} already has the tag {tag_name}; nothing was merged")
    if api.get_discussion_details(repo_id, number, repo_type="dataset").status == "draft":
        api.change_discussion_status(repo_id, number, "open", repo_type="dataset")
    api.merge_pull_request(repo_id, number, repo_type="dataset")
    api.create_tag(repo_id, tag=tag_name, repo_type="dataset")


class Pacer:
    """Spaces the calls of one process so that it makes at most ``per_second`` of them, on average."""

    def __init__(
        self,
        per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._gap = 1.0 / per_second
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next call may start."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            self._sleep(start - now)


PACER = Pacer(DOWNLOADS_PER_SECOND)


class Remote(Protocol):
    """A revision of a dataset whose Parquet files can be listed and read."""

    ref: str  # a tag, a commit, or refs/pr/<n>

    def files(self, folder: str) -> list[str]:
        """Parquet files under ``folder`` at this revision, sorted."""
        ...

    def read(self, path: str, columns: list[str]) -> pa.Table:
        """``columns`` of ``path``."""
        ...


class HubRemote:
    """A revision of a dataset: its Parquet files, each downloaded once to a local cache, then read there.

    Reading a Parquet file over the Hub's file system costs one request per byte range; a download costs one
    request per file, so every later read of the file is local.
    """

    def __init__(self, repo: str, ref: str, cache: Path = CACHE) -> None:
        self.repo, self.ref, self.cache = repo, ref, cache
        self._listing: list[str] | None = None  # one listing for the whole run
        self._local_paths: dict[str, Path] = {}  # each file once

    def files(self, folder: str) -> list[str]:
        """Parquet files under ``folder`` at this revision, sorted."""
        if self._listing is None:
            self._listing = HfApi().list_repo_files(self.repo, repo_type="dataset", revision=self.ref)
        return sorted(p for p in self._listing if p.startswith(f"{folder}/") and p.endswith(".parquet"))

    def _local(self, path: str) -> Path:
        """``path`` of the revision, downloaded on first use (retried on the Hub's 429 answers)."""
        if path not in self._local_paths:

            def load() -> Path:
                PACER.wait()
                return Path(
                    hf_hub_download(
                        self.repo, path, repo_type="dataset", revision=self.ref, cache_dir=str(self.cache)
                    )
                )

            self._local_paths[path] = retry.retry(load)
        return self._local_paths[path]

    def read(self, path: str, columns: list[str]) -> pa.Table:
        """``columns`` of ``path``."""
        return pq.read_table(self._local(path), columns=columns)


def commit_to_pr(repo: str, pr: int, operations: Sequence[CommitOperation], message: str) -> None:
    """One commit of ``operations`` to pull request ``pr`` of the dataset ``repo``.

    Retried, a minute apart and more, on a transient failure or when the Hub refuses a commit that races
    another (409 or 412).
    """
    api = HfApi()
    retry.retry(
        lambda: api.create_commit(
            repo, operations=operations, repo_type="dataset", revision=f"refs/pr/{pr}", commit_message=message
        ),
        first_s=60,
        again=_commit_again,
    )
    say(f"committed {message!r} to {repo} pull request {pr}")


def open_pull_request(repo: str, title: str) -> int:
    """Open an empty pull request on the dataset ``repo``; returns its number."""
    return int(HfApi().create_pull_request(repo, title=title, repo_type="dataset").num)


def operations(
    adds: Mapping[str, Path], deletes: Iterable[str], copies: Mapping[str, str] | None = None
) -> list[CommitOperation]:
    """One commit's operations: add (or replace) each file, copy, then delete the others.

    ``copies`` maps a new path to a file already in the repo: the Hub copies it, nothing is uploaded.
    """
    return [
        *(CommitOperationAdd(name, path) for name, path in adds.items()),
        *(CommitOperationCopy(src_path_in_repo=old, path_in_repo=new) for new, old in (copies or {}).items()),
        *(CommitOperationDelete(name) for name in deletes),
    ]


def add_to_pr(repo: str, pr: int, files: Mapping[str, Path], message: str) -> None:
    """One commit of ``files`` (path in the repo -> local file) to pull request ``pr`` of the dataset."""
    commit_to_pr(repo, pr, [CommitOperationAdd(name, path) for name, path in files.items()], message)


def _commit_again(error: BaseException) -> bool:
    """True for a transient failure, or a commit refused because another one raced it."""
    return retry.transient(error) or retry.status(error) in {
        HTTPStatus.CONFLICT,
        HTTPStatus.PRECONDITION_FAILED,
    }
