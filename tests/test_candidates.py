import cv2
import numpy as np

from diestudy import batch, candidates, synth


def test_coarse_scores_find_a_turned_rescaled_copy(tmp_path):
    """Positive control for the coarse screen: each coin's copy, turned 10 to 170 degrees and rescaled by 0.85 to
    1.2, must be its best partner among coins of other dies of the same type. (Telling dies apart is measured on
    labelled RRDP groups: rrdp_score.py --shortlist-only.)"""
    rng = np.random.default_rng(3)
    typ = synth.make_type(rng)
    paths, coin = [], []
    for d in range(5):
        img = synth.photograph(synth.strike(synth.make_die(typ, rng), rng, wear=0.2), rng, out_size=420)
        R = cv2.getRotationMatrix2D((210, 210), float(rng.uniform(10, 170)), float(rng.uniform(0.85, 1.2)))
        copy = cv2.warpAffine(img, R, (420, 420), borderValue=int(np.median(img[:5])))
        for tag, im in (("a", img), ("b", copy)):
            p = str(tmp_path / ("c%d%s.png" % (d, tag)))
            cv2.imwrite(p, im)
            paths.append(p)
            coin.append(d)
    keys, errors = batch.prepare_all(paths, str(tmp_path / "cache"))
    assert not errors
    ks = [keys[p] for p in paths]
    coin_of = dict(zip(ks, coin))
    order, S = candidates.coarse_scores(ks, str(tmp_path / "cache"))
    np.fill_diagonal(S, -1)
    hits = sum(coin_of[order[int(np.argmax(S[i]))]] == coin_of[k] for i, k in enumerate(order))
    assert hits >= 9, hits
    # the new-coin shortlist (identify.py): each copy as a query against the five originals, with
    # full_below lowered so the screen runs; its own original must be among its two best
    orig = [k for k, p in zip(ks, paths) if p.endswith("a.png")]
    copies = [k for k, p in zip(ks, paths) if p.endswith("b.png")]
    hits = sum(coin_of[q] in {coin_of[r] for r in candidates.coarse_query(q, orig, str(tmp_path / "cache"), k=2,
                                                                            full_below=1)} for q in copies)
    assert hits >= 4, hits
    assert candidates.coarse_query(copies[0], orig, str(tmp_path / "cache"), k=2) == sorted(orig)  # all, up to 250


def test_all_pairs_never_pairs_an_image_with_itself():
    assert candidates.all_pairs(["b", "a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]
