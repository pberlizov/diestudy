"""The aligned-pair network engine (diestudy.verify): crops, repeated hypotheses, the checksum gate and the scorer's
network columns. A small untrained network stands in for the real weights, which are not part of the package."""
import json
import os

import numpy as np
import pytest

from diestudy import batch, calibrate, match, prep, synth, verify

torch = pytest.importorskip("torch")


def _prepared(seed=0):
    rng = np.random.default_rng(seed)
    die = synth.make_die(synth.make_type(rng), rng)
    P = prep.prepare(synth.photograph(synth.strike(die, rng, wear=0.2, offset=np.zeros(2)), rng, out_size=520,
                                      realistic=True))
    return P, match.sift_features(P.image, P.mask)


def _small_nets(folder, n=2, width=4):
    from diestudy import verify_net
    torch.manual_seed(0)
    nets = []
    for k in range(n):
        name = "verify_f%d.pt" % k
        torch.save({"state": verify_net.Net(width).state_dict(), "width": width, "epoch": 0, "val_auc": 0.5},
                   os.path.join(folder, name))
        nets.append({"file": name, "sha256": verify.sha256(os.path.join(folder, name))})
    open(os.path.join(folder, "link_print_net.json"), "w").write("not used here")
    json.dump({"networks": nets, "link_model": "link_print_net.json"}, open(os.path.join(folder, "nets.json"), "w"))
    return folder


def test_crop_of_a_coin_with_itself_repeats_it_inside_the_shared_disc():
    P, _ = _prepared(1)
    Am = match.inner_disc(P.mask)
    X = verify.crop_pair(P.image, Am, P.image, Am, np.array([[1, 0, 0], [0, 1, 0]], np.float32))
    assert X.shape == (3, verify.R, verify.R) and X.dtype == np.uint8
    inside = X[2] == 255
    assert inside.mean() > 0.5 and np.array_equal(X[0][inside], X[1][inside])
    assert not X[0][X[2] == 0].any()


def test_repeated_hypotheses_count_once():
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    near, far = I.copy(), I.copy()
    near[0, 2] += 1.5
    far[0, 2] += 5.0
    assert [n for n, _ in verify.distinct([("a", I), ("b", near), ("c", far)])] == ["a", "c"]


def test_a_changed_byte_in_the_weights_is_refused(tmp_path):
    folder = _small_nets(str(tmp_path))
    assert verify.available(folder) and len(verify.networks(folder)) == 2
    path = os.path.join(folder, "verify_f1.pt")
    raw = bytearray(open(path, "rb").read())
    raw[len(raw) // 2] ^= 1
    open(path, "wb").write(bytes(raw))
    verify._networks.cache_clear()
    with pytest.raises(ValueError, match="checksum"):
        verify.networks(folder)
    verify._networks.cache_clear()


def test_scorer_adds_the_network_columns_and_leaves_the_rest(tmp_path, monkeypatch):
    """The network is opt-in: with net the scorer adds logit and hmax (hmax at least the logit, since the chosen
    alignment is among those scored) and every other feature stays as it was; the scorer version changes."""
    cache = tmp_path / "cache"
    cache.mkdir()
    keys = []
    for seed in (2, 3):
        P, (pts, des) = _prepared(seed)
        key = "k%d" % seed
        np.savez_compressed(cache / (key + ".npz"), image=P.image, mask=P.mask, silhouette=P.silhouette,
                            circle=np.array(P.circle), method=P.method, quality=json.dumps(P.quality), pts=pts, des=des)
        keys.append(key)
    monkeypatch.setenv("DIESTUDY_NET_DIR", _small_nets(str(tmp_path)))
    verify._networks.cache_clear()
    plain = batch.score_pairs([tuple(keys)], str(cache))
    withnet = batch.score_pairs([tuple(keys)], str(cache), net=True)
    assert set(withnet.columns) - set(plain.columns) == set(calibrate.NET)
    for c in plain.columns:
        assert plain[c].iloc[0] == withnet[c].iloc[0] or (plain[c].iloc[0] != plain[c].iloc[0])
    assert np.isfinite(withnet.logit.iloc[0]) and withnet.hmax.iloc[0] >= withnet.logit.iloc[0] - 1e-6
    assert batch.scorer_version(True, True) != batch.scorer_version(True)
    verify._networks.cache_clear()
