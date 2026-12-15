from pampa_corpus.build import release
from pampa_corpus.hub import Revision

SHA_A = "a" * 40
CARD = "7 sentences were translated into English with NLLB (1,234 distinct texts from 3 source languages)."


def test_fetch_corpus(tmp_path, monkeypatch):
    calls = []
    readme = tmp_path / "README.md"
    readme.write_text(f"see https://huggingface.co/datasets/me/up/tree/{SHA_A}")
    monkeypatch.setattr(release.hub, "snapshot", lambda *a: calls.append(("snapshot", *a)))
    monkeypatch.setattr(release.hub, "download", lambda *a: calls.append(("download", *a)) or readme)
    work, out = tmp_path / "work", tmp_path / "out"
    release.fetch_corpus("me/corpus", Revision("v1.0"), out, work)
    assert calls == [
        ("snapshot", "me/corpus", "v1.0", out, ["data/*", "polygons/*"]),
        ("download", "me/corpus", "README.md", "v1.0", work / "corpus"),
    ]
    assert not list(work.glob("*.json"))
