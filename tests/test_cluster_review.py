"""Bar B5 and clustering checks: reviewer decisions change the result, conflicts are found, the page is safe."""
import json
import os

import cv2
import numpy as np

from diestudy import batch, cluster, review, synth


def test_cannot_link_splits_a_chain():
    ids = ["a", "b", "c"]
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    dist = [0.1, 0.1, 0.4]
    lab = cluster.agglomerative(ids, pairs, dist, 0.5, linkage="single", far=1.0)
    assert lab["a"] == lab["c"]
    out = cluster.enforce_cannot_link(lab, {frozenset(("a", "c"))}, pairs, dist)
    assert out["a"] != out["c"]


def test_decisions_roundtrip(tmp_path):
    ids = ["a", "b", "c", "d"]
    pairs = [("a", "b"), ("c", "d"), ("a", "c")]
    dist = [0.2, 0.2, 0.9]
    before = cluster.agglomerative(ids, pairs, dist, 0.5, linkage="average", far=1.0)
    assert before["a"] != before["c"]
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps({"study": "t", "decisions": [{"a": "a", "b": "c", "decision": "same"},
                                                            {"a": "c", "b": "d", "decision": "different"}]}))
    dec = review.read_decisions(str(path))
    adj, cannot = cluster.apply_decisions(pairs, dist, dec)
    after = cluster.agglomerative(ids, pairs, adj, 0.5, linkage="single", far=1.0)
    after = cluster.enforce_cannot_link(after, cannot, pairs, adj)
    assert after["a"] == after["c"]
    assert after["c"] != after["d"]


def test_merge_decisions_flags_disagreement(tmp_path):
    a = tmp_path / "alice.json"
    b = tmp_path / "bob.json"
    a.write_text(json.dumps({"decisions": [{"a": "x", "b": "y", "decision": "same"}, {"a": "x", "b": "z", "decision": "unsure"}]}))
    b.write_text(json.dumps({"decisions": [{"a": "y", "b": "x", "decision": "different"}, {"a": "z", "b": "x", "decision": "same"}]}))
    merged, disputed = review.merge_decisions([str(a), str(b)])
    assert ("x", "y") not in merged and len(disputed) == 1
    assert merged[("x", "z")] == "same"


def test_conflict_triangle_found():
    labels = {"a": 0, "b": 0, "c": 0}
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    out = cluster.conflicts(labels, pairs, [0.95, 0.95, 0.02])
    assert len(out) == 1 and out[0][1] == "b"


def test_conflicts_skip_an_image_paired_with_itself():
    # a pairs.csv written by 0.4.0 can hold (k, k) when two coins share one photograph
    out = cluster.conflicts({"a": 0, "b": 0, "c": 0}, [("a", "a"), ("a", "b"), ("b", "c"), ("a", "c")],
                            [0.999, 0.95, 0.95, 0.02])
    assert len(out) == 1 and out[0][1] == "b"


def test_review_page_escapes_labels(tmp_path):
    rng = np.random.default_rng(0)
    typ = synth.make_type(rng)
    die = synth.make_die(typ, rng)
    paths = []
    for i in range(3):
        p = tmp_path / ("c%d.jpg" % i)
        cv2.imwrite(str(p), synth.photograph(synth.strike(die, rng), rng))
        paths.append(str(p))
    keys, err = batch.prepare_all(paths, str(tmp_path / "cache"))
    assert not err
    ks = [keys[p] for p in paths]
    df = batch.score_pairs([(ks[0], ks[1]), (ks[0], ks[2])], str(tmp_path / "cache"))
    df["p"] = [0.6, 0.4]
    evil = '</script><script>alert(1)</script>'
    page = review.build(df, str(tmp_path / "cache"), str(tmp_path / "review"), "test", labels={ks[0]: evil})
    text = open(page, encoding="utf-8").read()
    assert "<script>alert(1)" not in text
    assert text.count("img/p00000_a.jpg") == 1 and os.path.exists(tmp_path / "review" / "img" / "p00001_d.jpg")


def _two_dies():
    import itertools
    ids = list("abcdefgh")
    die = dict(zip(ids, [0, 0, 0, 1, 1, 1, 2, 3]))
    prs = list(itertools.combinations(ids, 2))
    p = [0.9 if die[a] == die[b] else 0.05 for a, b in prs]
    p[prs.index(("a", "d"))] = 0.45
    return ids, prs, p


def test_confirmed_link_merges_two_dies():
    """Planted fault of the night-1 rule: a confirmed pair at distance 0 left average linkage to pull its two coins
    out of their dies (4 dies became 5). A confirmed link must merge the two dies (4 become 3)."""
    from diestudy import cluster
    ids, prs, p = _two_dies()
    lab = cluster.form(ids, prs, p, {("a", "d"): "same"}, 0.5, "average")
    assert len(set(lab.values())) == 3 and len({lab[k] for k in "abcdef"}) == 1
    q = [1.0 if x == ("a", "d") else v for x, v in zip(prs, p)]
    old = cluster.agglomerative(ids, prs, [1 - v for v in q], 0.5, linkage="average", far=1.0)
    assert len(set(old.values())) == 5


def test_rejected_link_splits_a_die_and_decisions_bind_in_either_order():
    from diestudy import cluster
    ids, prs, p = _two_dies()
    lab = cluster.form(ids, prs, p, {("b", "a"): "different"}, 0.5, "average")
    assert lab["a"] != lab["b"]
    assert len(set(lab.values())) == 5


def test_dies_are_numbered_by_size_then_manifest_order():
    from diestudy import pipeline
    keys = ["a", "b", "c", "d", "e", "f"]
    labels = {"a": 7, "b": 3, "c": 3, "d": 9, "e": 9, "f": 9}
    assert pipeline.number_dies(labels, keys) == {"a": 3, "b": 2, "c": 2, "d": 1, "e": 1, "f": 1}
