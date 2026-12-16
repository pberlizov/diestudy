"""diestudy run --net end to end through the large-set path (picks by the die embedding, rule xhstop_maxrank) with the
release's weights, on a synthetic study made 'large' by shrinking the set-size constants. Needs the weight files:
set DIESTUDY_TEST_RELEASE_DIR to a folder holding them."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

REAL = os.environ.get("DIESTUDY_TEST_RELEASE_DIR")
pytestmark = pytest.mark.skipif(not REAL, reason="set DIESTUDY_TEST_RELEASE_DIR to a folder with the weight files")


def test_measured_run_writes_xhstop_scores_and_the_place_view_reads_them(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from diestudy import pipeline, placement, ranking, serve, synth, weights
    monkeypatch.setenv("DIESTUDY_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.delenv("DIESTUDY_NET_DIR", raising=False)
    weights.fetch(base_url="file://" + os.path.abspath(REAL), log=lambda *_: None)
    monkeypatch.setattr(ranking, "SMALL_SET", 20)
    monkeypatch.setattr(pipeline, "SHORTLIST_K", 5)
    monkeypatch.setattr(placement, "PICKS", 3)

    rng = np.random.default_rng(3)
    typ = synth.make_type(rng)
    dies = [synth.make_die(typ, rng) for _ in range(8)]
    rows = []
    for d in range(8):
        for i in range(5):
            p = str(tmp_path / ("c%d_%d.png" % (d, i)))
            cv2.imwrite(p, synth.photograph(synth.strike(dies[d], rng, wear=0.2), rng, out_size=320))
            rows.append({"image": p, "coin": "c%02d_%d" % (d, i), "side": "obv", "type": "T", "true_die": d})
    man = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    out = str(tmp_path / "out")
    info = pipeline.run(str(man), out, jobs=int(os.environ.get("OMP_NUM_THREADS", "4")), net=True)

    assert info["placement"] == {"T obv": "xhstop_maxrank"}
    assert info["picks_scored"] > 0
    pairs = pd.read_csv(os.path.join(out, "pairs.csv"))
    assert pairs.pick.sum() == info["picks_scored"] and pairs.hmax.notna().all()
    keys, R, T, rule, tie = placement.load(out)[("T", "obv")]
    assert rule == "xhstop_maxrank" and R.shape == (40, 40)
    assert tie is not None and tie.shape == (40, 40)  # the tie key: the embedding cosine
    assert np.isfinite(R).all() and np.isfinite(T).all()

    # a truthful reviewer in the Place view answers the questions ranking.simulate counts on the saved matrices
    m = pd.read_csv(man)
    S = serve.Study(out, os.path.join(out, "cache"))
    coins = pd.read_csv(os.path.join(out, "dies.csv"))
    true = dict(zip(coins.key, coins.coin.map(dict(zip(m.coin, m.true_die)))))
    order = sorted(keys, key=lambda k: (coins.set_index("key").coin[k], k))
    sim = ranking.simulate([keys.index(k) for k in order], [true[k] for k in order], R, T, tie=tie)
    assert sim["decisions"] >= 40 - 8  # at least one question per coin after each die's first
    s = S.sessions[("T", "obv")]
    made, asked = {}, 0
    while s.current() is not None:
        k = s.current()
        c = s.candidates()
        if true[k] in made:
            asked += [x["die"] for x in c].index(made[true[k]]) + 1
            s.place(made[true[k]])
        else:
            asked += sum(x["asked"] for x in c)
            made[true[k]] = s.place(None)[1]
    assert asked == sim["decisions"]
    json.dump(sim, open(os.path.join(out, "sim.json"), "w"))
