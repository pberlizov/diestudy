"""End to end: a folder of photographs to a study with the shipped models, then a rerun with decisions."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from diestudy import cli, pipeline, synth

pytestmark = pytest.mark.skipif(not os.path.exists(pipeline.default_models(False)["photo"]),
                                reason="shipped models not built")


def _folder(tmp_path):
    rng = np.random.default_rng(5)
    root = tmp_path / "photos"
    truth = {}
    for t in range(2):
        typ = synth.make_type(rng)
        (root / ("Type%d" % t)).mkdir(parents=True)
        for d in range(4):
            die = synth.make_die(typ, rng)
            for c in range(3):
                name = "T%d_d%d_c%d_obv.jpg" % (t, d, c)
                cv2.imwrite(str(root / ("Type%d" % t) / name), synth.photograph(synth.strike(die, rng), rng))
                truth["Type%d/T%d_d%d_c%d" % (t, t, d, c)] = "%d-%d" % (t, d)
    return root, truth


def test_folder_to_reviewed_study(tmp_path):
    root, truth = _folder(tmp_path)
    out = tmp_path / "out"
    cli.main(["study", str(root), str(out), "--no-review", "--no-xfeat", "--jobs", "2"])
    for f in ("report.html", "plates.html", "dies.csv", "study.xlsx", "nomisma.ttl", "manifest.csv"):
        assert (out / f).exists(), f
    page = (out / "report.html").read_text()
    assert "<h2>Reliability</h2>" in page and "diestudy review" in page
    dies = pd.read_csv(out / "dies.csv")
    assert len(dies) == 24 and set(dies.coin) == set(truth)
    pairs = pd.read_csv(out / "pairs.csv")
    p_of = {frozenset((a, b)): p for a, b, p in zip(pairs.key_a, pairs.key_b, pairs.p_final)}
    for r in dies.itertuples():
        mates = dies[(dies.die == r.die) & (dies.key != r.key)].key
        if len(mates):  # p_best is the best link to a die-mate, p_min the weakest
            links = [p_of.get(frozenset((r.key, k)), 0.0) for k in mates]
            assert np.isclose(r.p_best, max(links)) and np.isclose(r.p_min, min(links))
    run = json.load(open(out / "run.json"))
    assert run["model"].startswith("the photo and print link models") and run["clustering"]
    # a reviewer confirms one link across two predicted dies and marks one coin unreadable
    keys = dict(zip(dies.coin, dies.key))
    a, b = keys["Type0/T0_d0_c0"], keys["Type0/T0_d0_c1"]
    json.dump({"decisions": [{"a": a, "b": b, "decision": "same"}], "unreadable": [keys["Type1/T1_d3_c2"]]},
              open(out / "decisions.json", "w"))
    cli.main(["run", str(out / "manifest.csv"), str(out), "--decisions", str(out / "decisions.json"), "--no-xfeat",
              "--jobs", "2"])
    run2 = json.load(open(out / "run.json"))
    assert run2["pairs_new"] == 0 and run2["pairs_reused"] == run["pairs_scored"]  # nothing rescored
    dies = pd.read_csv(out / "dies.csv").set_index("coin")
    assert dies.loc["Type0/T0_d0_c0", "die"] == dies.loc["Type0/T0_d0_c1", "die"]
    assert dies.loc["Type1/T1_d3_c2", "die"] == "unreadable"


def test_interrupted_scoring_resumes_from_its_chunks(tmp_path):
    """Chunks written by an interrupted run of the same scorer are read back and not scored again; chunks of another
    scorer are ignored (planted: values that would show if they were read); the chunk files go once the run ends."""
    root, _ = _folder(tmp_path)
    full = tmp_path / "full"
    cli.main(["study", str(root), str(full), "--no-review", "--no-xfeat", "--jobs", "2"])
    run = json.load(open(full / "run.json"))
    ref = pd.read_csv(full / "pairs.csv").set_index(["key_a", "key_b"])
    out = tmp_path / "resumed"
    done = ref.iloc[: len(ref) // 2].drop(columns=[c for c in pipeline.DERIVED if c in ref]).reset_index()
    part = out / "partial_scores" / run["scorer"]
    part.mkdir(parents=True)
    done.to_csv(part / "first.csv", index=False)
    stale = out / "partial_scores" / "another-scorer"
    stale.mkdir()
    ref.iloc[len(ref) // 2:].assign(hp_ncc=9.0).reset_index().to_csv(stale / "x.csv", index=False)
    cli.main(["study", str(root), str(out), "--no-review", "--no-xfeat", "--jobs", "2"])
    run2 = json.load(open(out / "run.json"))
    assert run2["pairs_resumed"] == len(done) and run2["pairs_new"] == len(ref) - len(done)
    got = pd.read_csv(out / "pairs.csv").set_index(["key_a", "key_b"]).loc[ref.index]
    assert np.allclose(got.hp_ncc, ref.hp_ncc) and (got.hp_ncc < 9).all()
    assert not (out / "partial_scores").exists()


def test_two_coins_with_one_photograph(tmp_path):
    """A museum export can attach one photograph to two objects: identical files share one key. The study must finish
    (0.4.0 paired the image with itself and stopped at the end), name the coins, and put them on one die."""
    root, truth = _folder(tmp_path)
    src = root / "Type0" / "T0_d1_c0_obv.jpg"
    (root / "Type0" / "T0_d1_c9_obv.jpg").write_bytes(src.read_bytes())
    out = tmp_path / "out"
    cli.main(["study", str(root), str(out), "--no-review", "--no-xfeat", "--jobs", "2"])
    pairs = pd.read_csv(out / "pairs.csv")
    assert not (pairs.key_a == pairs.key_b).any()
    run = json.load(open(out / "run.json"))
    assert run["same_photograph"] == [["Type0/T0_d1_c0 obv", "Type0/T0_d1_c9 obv"]]
    dies = pd.read_csv(out / "dies.csv").set_index("coin")
    assert len(dies) == 25
    assert dies.loc["Type0/T0_d1_c0", "die"] == dies.loc["Type0/T0_d1_c9", "die"]
