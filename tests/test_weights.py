"""diestudy.weights: the manifests list the release's large files; fetch keeps only files whose checksum matches;
the loaders find fetched files and refuse a changed one."""
import hashlib
import os

import pytest

from diestudy import weights


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def test_manifests_list_the_embedding_and_two_networks():
    got = {(e["kind"], e["file"]) for e in weights.listed()}
    assert got == {("embed", "embed_rrdp.pt"), ("net", "archive_f0s0.pt"), ("net", "archive_f0s1.pt")}
    for e in weights.listed():
        assert len(e["sha256"]) == 64 and int(e["sha256"], 16) >= 0 and e["bytes"] > 1e6


@pytest.fixture
def fake_release(tmp_path, monkeypatch):
    """A release folder holding one small 'network', and a manifest entry for it; nothing in the package."""
    src = tmp_path / "release"
    src.mkdir()
    data = os.urandom(4096)
    (src / "tiny.pt").write_bytes(data)
    entry = {"kind": "net", "file": "tiny.pt", "sha256": _sha(data), "bytes": len(data)}
    monkeypatch.setattr(weights, "listed", lambda: [entry])
    monkeypatch.setenv("DIESTUDY_WEIGHTS", str(tmp_path / "home"))
    return src, entry


def test_fetch_keeps_a_file_whose_checksum_matches(fake_release):
    src, entry = fake_release
    assert weights.status()[0][1] is None
    got = weights.fetch(base_url=src.as_uri(), log=lambda *_: None)
    assert got == [os.path.join(weights.home(), "net", "tiny.pt")]
    assert weights.status()[0][2] is True
    assert weights.fetch(base_url=src.as_uri(), log=lambda *_: None) == got  # present and verified: not fetched again


def test_fetch_refuses_a_changed_file_and_leaves_nothing(fake_release):
    src, entry = fake_release
    (src / "tiny.pt").write_bytes(os.urandom(4096))
    with pytest.raises(ValueError, match="checksum"):
        weights.fetch(base_url=src.as_uri(), log=lambda *_: None)
    folder = os.path.join(weights.home(), "net")
    assert os.listdir(folder) == []


def test_status_marks_a_changed_local_file_wrong(fake_release):
    src, entry = fake_release
    weights.fetch(base_url=src.as_uri(), log=lambda *_: None)
    path = os.path.join(weights.home(), "net", "tiny.pt")
    with open(path, "r+b") as f:
        f.write(b"\0")
    e, p, ok = weights.status()[0]
    assert p == path and ok is False


REAL = os.environ.get("DIESTUDY_TEST_RELEASE_DIR")  # a folder holding the release's .pt files


@pytest.mark.skipif(not REAL, reason="set DIESTUDY_TEST_RELEASE_DIR to a folder with the release's weight files")
def test_real_release_fetches_and_loads(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from diestudy import embed, verify
    monkeypatch.setenv("DIESTUDY_WEIGHTS", str(tmp_path / "home"))
    monkeypatch.delenv("DIESTUDY_NET_DIR", raising=False)
    weights.fetch(base_url="file://" + os.path.abspath(REAL), log=lambda *_: None)
    assert all(ok for _, _, ok in weights.status())
    assert embed.available() and verify.available()
    verify._networks.cache_clear()
    assert len(verify.networks()) == 2
    assert sum(p.numel() for p in embed.load(device="cpu").parameters()) > 2e7
    path = weights.locate("net", "archive_f0s1.pt")
    with open(path, "r+b") as f:  # a changed network is refused
        f.seek(-8, 2)
        f.write(b"\0" * 8)
    verify._networks.cache_clear()
    with pytest.raises(ValueError, match="checksum"):
        verify.networks()
    verify._networks.cache_clear()
