import json

from georeset.build import release
from georeset.hub import Revision

SHA_A, SHA_B = "a" * 40, "0123456789" * 4
CARD = "7 sentences were translated into English with NLLB (1,234 distinct texts from 3 source languages)."


def test_card_revisions():
    card = (
        f"* [`me/a` @ `aaaaaaa`](https://huggingface.co/datasets/me/a/tree/{SHA_A})\n"
        f"* [`me/b-c.d` @ `0123456`](https://huggingface.co/datasets/me/b-c.d/tree/{SHA_B})\n"
        "* [`me/x`](https://huggingface.co/datasets/me/x/tree/main)\n"
    )
    assert release.card_revisions(card) == {"me/a": SHA_A, "me/b-c.d": SHA_B}


def test_fetch_corpus(tmp_path, monkeypatch):
    calls = []
    readme = tmp_path / "README.md"
    readme.write_text(f"see https://huggingface.co/datasets/me/up/tree/{SHA_A}")
    monkeypatch.setattr(release.hub, "snapshot", lambda *a: calls.append(("snapshot", *a)))
    monkeypatch.setattr(release.hub, "download", lambda *a: calls.append(("download", *a)) or readme)
    work, out = tmp_path / "work", tmp_path / "out"
    release.fetch_corpus("me/corpus", Revision("v1.0"), out, work)
    assert calls == [
        ("snapshot", "me/corpus", "v1.0", out, ["data/*", "unlabelled/*", "polygons/*"]),
        ("download", "me/corpus", "README.md", "v1.0", work / "corpus"),
    ]
    assert (work / "revisions.json").read_text() == json.dumps({"me/up": SHA_A}, indent=2)


def test_code_reference_is_the_repository_outside_an_image(monkeypatch):
    monkeypatch.delenv("GEORESET_IMAGE", raising=False)
    assert release.code_reference() == release.CODE_URL


def test_code_reference_names_the_image_a_job_ran_from(monkeypatch):
    image = "cr.hf.co/noeflandre/georeset-corpus@sha256:" + "a" * 64
    monkeypatch.setenv("GEORESET_IMAGE", image)
    assert release.code_reference() == f"{release.CODE_URL}, run from the container image `{image}`"
