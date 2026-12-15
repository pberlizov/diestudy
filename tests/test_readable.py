import numpy as np
import pandas as pd

from diestudy import match, prep, readable, synth


def test_ruined_specimen_measures_differ_from_a_readable_one():
    rng = np.random.default_rng(0)
    typ = synth.make_type(rng)
    img = synth.photograph(synth.strike(synth.make_die(typ, rng), rng, wear=0.2), rng, out_size=500)
    good = prep.prepare(img)
    bad = prep.prepare(synth.ruin(img, rng))
    mg = readable.measures(good, len(match.sift_features(good.image, good.mask)[1]))
    mb = readable.measures(bad, len(match.sift_features(bad.image, bad.mask)[1]))
    assert all(np.isfinite(list(mb.values()))) and all(np.isfinite(list(mg.values())))
    assert mb["noise_ratio"] > 1.4 * mg["noise_ratio"]  # fine noise swamps the design's detail


def test_labels_need_die_mates():
    pairs = pd.DataFrame({"key_a": ["a", "a", "c", "e"], "key_b": ["b", "c", "d", "f"],
                          "same_die": [True, True, False, True], "p": [0.9, 0.05, 0.99, 0.02]})
    lab = readable.labels(pairs)
    assert lab["a"] == 0 and lab["b"] == 0  # a-b found
    assert lab["c"] == 1  # c has a die-mate (a) but its only true link scores 0.05
    assert lab["e"] == 1 and lab["f"] == 1
    assert "d" not in lab.index  # no die-mates: unlabelled


def test_held_out_scores_separate_planted_unreadable_images():
    rng = np.random.default_rng(1)
    n = 400
    y = (rng.random(n) < 0.2).astype(float)
    X = pd.DataFrame({m: rng.normal(0, 1, n) for m in readable.MEASURES}, index=["k%d" % i for i in range(n)])
    X["hp_std"] -= 2.5 * y
    X["log_features"] -= 2.0 * y
    group = pd.Series(["g%d" % (i % 8) for i in range(n)], index=X.index)
    p = readable.held_out(X, pd.Series(y, index=X.index), group)
    assert ((p >= 0.5) == (y == 1)).mean() > 0.9
