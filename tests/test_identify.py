"""New coins matched to a labelled archive (diestudy.identify): dies ranked by their best pair, ties broken by the raw
link score, a coin whose best die stays under p 0.5 reported as a new die; end to end, a fresh strike of a known die
must find that die first and outscore a coin of a die the archive lacks."""
import numpy as np
import pandas as pd

from diestudy import batch, calibrate, identify, prep, synth


def test_dies_rank_by_probability_then_score_and_weak_matches_are_new_dies():
    scored = pd.DataFrame({"key_a": ["q1"] * 4 + ["q2"] * 2, "key_b": ["a", "b", "c", "d", "a", "c"],
                           "p": [0.001, 0.001, 0.9, 0.001, 0.3, 0.2], "score": [-3.0, -1.0, 4.0, -2.0, 0.1, -0.5]})
    die_of = {"a": "D0", "b": "D1", "c": "D2", "d": "D1"}
    coin_of = {k: "coin_" + k for k in die_of}
    qinfo = pd.DataFrame({"coin": ["n1", "n2"], "side": "obv", "type": "T"}, index=["q1", "q2"])
    res, best = identify.rank_dies(scored, die_of, coin_of, qinfo, top=5)
    r1 = res[res.coin == "n1"]
    assert r1.die.tolist() == ["D2", "D1", "D0"] and r1.matched_coin.tolist()[1] == "coin_b"
    assert r1.verdict.iloc[0] == "known die"
    assert res[res.coin == "n2"].verdict.iloc[0].startswith("new die")


def test_a_new_strike_finds_its_die_and_outscores_an_unknown_die(tmp_path):
    """The shipped photo model was fitted on Juillac photographs and reads synthetic pairs as far from any link, so
    the link model here is fitted on synthetic dies of two other types (the --model path)."""
    rng = np.random.default_rng(5)

    def save(name, die):
        img = synth.photograph(synth.strike(die, rng, wear=0.2, offset=np.zeros(2)), rng, out_size=520, realistic=True)
        path = str(tmp_path / (name + ".jpg"))
        prep.save_image(path, img)
        return path

    train = []
    for t in ("U", "V"):
        typ = synth.make_type(rng)
        for d in range(3):
            die = synth.make_die(typ, rng)
            train += [{"image": save("%s%d_%d" % (t, d, s), die), "type": t, "die": "%s%d" % (t, d)} for s in range(3)]
    train = pd.DataFrame(train)
    keys, _ = batch.prepare_all(train.image.tolist(), str(tmp_path / "cache"))
    train["key"] = [keys[p] for p in train.image]
    prs = [(a, b) for _, g in train.groupby("type") for i, a in enumerate(g.key) for b in g.key.iloc[i + 1:]]
    sc = batch.score_pairs(prs, str(tmp_path / "cache"))
    info_t = train.set_index("key")
    y = (info_t.loc[sc.key_a, "die"].values == info_t.loc[sc.key_b, "die"].values).astype(int)
    lm = calibrate.LinkModel(calibrate.COLUMNS + calibrate.LOCAL)
    lm.fit(sc, y, info_t.loc[sc.key_a, "type"].values)
    lm.save(str(tmp_path / "synthetic_link.joblib"))

    typ = synth.make_type(rng)
    dies = [synth.make_die(typ, rng) for _ in range(4)]
    ref = pd.DataFrame([{"image": save("r%d_%d" % (d, s), dies[d]), "coin": "r%d_%d" % (d, s), "side": "obv",
                         "type": "T", "die": "D%d" % d} for d in range(3) for s in range(2)])
    new = pd.DataFrame([{"image": save("q_known", dies[1]), "coin": "q_known", "side": "obv", "type": "T"},
                        {"image": save("q_unknown", dies[3]), "coin": "q_unknown", "side": "obv", "type": "T"}])
    (tmp_path / "q_broken.jpg").write_bytes(b"not an image")  # an unreadable query leaves the run and nothing else
    new = pd.concat([new, pd.DataFrame([{"image": str(tmp_path / "q_broken.jpg"), "coin": "q_broken", "side": "obv",
                                         "type": "T"}])], ignore_index=True)
    info = identify.run(ref, new, str(tmp_path / "out"), jobs=1, xfeat=False, cache=str(tmp_path / "cache"),
                        link_model=str(tmp_path / "synthetic_link.joblib"))
    res = pd.read_csv(tmp_path / "out" / "identify.csv")
    top = res[res["rank"] == 1].set_index("coin")
    assert info["matched"] == 2 and info["pairs_scored"] == 12 and "q_broken" not in set(res.coin)
    assert top.loc["q_known", "die"] == "D1"
    assert top.loc["q_known", "score"] > top.loc["q_unknown", "score"]
    assert (tmp_path / "out" / "review" / "index.html").exists()
