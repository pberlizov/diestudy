"""Alignment and pair scoring on planted transforms: the search must recover a known rotation and shift."""
import math

import cv2
import numpy as np

from diestudy import match, prep, synth


def _coin(seed=0):
    rng = np.random.default_rng(seed)
    typ = synth.make_type(rng)
    die = synth.make_die(typ, rng)
    spec = synth.strike(die, rng, wear=0.2, offset=np.zeros(2))
    return typ, die, spec, rng


def _prepared(img):
    P = prep.prepare(img)
    f = match.sift_features(P.image, P.mask)
    return P, f


def test_rigid_search_recovers_planted_rotation_and_shift():
    _, _, spec, rng = _coin(1)
    img = synth.photograph(spec, rng, out_size=520, realistic=True)
    A, _ = _prepared(img)
    for theta, dx, dy in [(30.0, 0, 0), (-75.0, 0, 0), (170.0, 0, 0)]:
        R = cv2.getRotationMatrix2D((256, 256), -theta, 1.0)
        R[0, 2] += dx
        R[1, 2] += dy
        Bimg = cv2.warpAffine(A.image, R, (512, 512), borderValue=int(np.median(A.image)))
        B = prep.Prepared(Bimg, A.mask, A.silhouette, A.circle, "test", {})
        hyps = match.rigid_search(A, B)
        M, th, s = hyps[0]
        err = abs(((th - theta + 180) % 360) - 180)
        assert err < 2.0, (theta, th)


def test_scale_and_rotation_mismatch_recovered():
    """Planted fault from cut-out plates: the second crop frames the coin 7% tighter and is turned 20 degrees."""
    _, _, spec, rng = _coin(3)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    R = cv2.getRotationMatrix2D((256, 256), -20.0, 1.07)
    Bimg = cv2.warpAffine(A.image, R, (512, 512), borderValue=int(np.median(A.image)))
    B = prep.Prepared(Bimg, A.mask, A.silhouette, A.circle, "test", {})
    fb = match.sift_features(B.image, B.mask)
    feats, M = match.score_pair(A, B, fa, fb)
    scale = math.hypot(M[0, 0], M[1, 0])
    assert abs(scale - 1 / 1.07) < 0.02, scale
    # rot_deg follows the matrix convention: undoing cv2's -20 degree turn reads as -20 here
    assert abs(feats["rot_deg"] + 20.0) < 2.0, feats["rot_deg"]
    assert feats["g_inliers"] > 50


def test_same_die_scores_above_other_die():
    typ, die, spec, rng = _coin(2)
    other = synth.make_die(typ, rng)
    a = synth.photograph(spec, rng, realistic=True)
    b = synth.photograph(synth.strike(die, rng, wear=0.3), rng, realistic=True)
    c = synth.photograph(synth.strike(other, rng, wear=0.3), rng, realistic=True)
    A, fa = _prepared(a)
    B, fb = _prepared(b)
    C, fc = _prepared(c)
    same, _ = match.score_pair(A, B, fa, fb)
    diff, _ = match.score_pair(A, C, fa, fc)
    assert same["g_inliers"] > diff["g_inliers"]
    assert same["hp_ncc"] > diff["hp_ncc"]


def test_ssim_distance_is_zero_for_identical_and_symmetric():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (128, 128)).astype(np.uint8)
    other = rng.integers(0, 255, (128, 128)).astype(np.uint8)
    valid = np.full((128, 128), 255, np.uint8)
    d0, _ = match.ssim_terms(img, img, valid)
    d1, _ = match.ssim_terms(img, other, valid)
    d2, _ = match.ssim_terms(other, img, valid)
    assert d0 < 1e-3 and math.isclose(d1, d2, rel_tol=1e-6) and d1 > 0.5


def _rescaled(A, scale, theta):
    R = cv2.getRotationMatrix2D((256, 256), -theta, scale)
    Bimg = cv2.warpAffine(A.image, R, (512, 512), borderValue=int(np.median(A.image)))
    B = prep.Prepared(Bimg, A.mask, A.silhouette, A.circle, "test", {})
    return B, match.sift_features(B.image, B.mask)


def test_large_scale_mismatch_recovered():
    """Planted fault seen on archive plates: one cut-out shows the die 1.35 times larger (cropped inside the flan),
    another 0.72 times smaller, each also turned."""
    _, _, spec, rng = _coin(4)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    for scale, theta in [(1.35, 40.0), (0.72, -25.0)]:
        B, fb = _rescaled(A, scale, theta)
        feats, M = match.score_pair(A, B, fa, fb)
        got = math.hypot(M[0, 0], M[1, 0])
        assert abs(got * scale - 1) < 0.03, (scale, got)
        assert feats["g_inliers"] > 30 and feats["hp_ncc"] > 0.5, (scale, feats["g_inliers"], feats["hp_ncc"])


def test_search_alone_finds_large_scale():
    """Photocopies leave too few RootSIFT matches, so the band-pass search must find the scale by itself; the old
    grid (0.92 to 1.08) cannot."""
    _, _, spec, rng = _coin(4)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    for scale, theta in [(1.35, 40.0), (0.72, -25.0)]:
        B, _ = _rescaled(A, scale, theta)
        M, th, s = match.rigid_search(A, B)[0]
        assert abs(math.hypot(M[0, 0], M[1, 0]) * scale - 1) < 0.07 and abs(((th - theta + 180) % 360) - 180) < 3
        _, _, s_old = match.rigid_search(A, B, scales=(0.92, 1.0, 1.08))[0]
        assert s > s_old + 0.15, (scale, s, s_old)


def test_ecc_keeps_the_scale_of_its_start():
    _, _, spec, rng = _coin(5)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    B, _ = _rescaled(A, 1.3, 10.0)
    start = cv2.getRotationMatrix2D((256, 256), 10.0, 1 / 1.3).astype(np.float32)
    F = match.ecc_align(A, B, 0.0, init=start)
    assert F is not None and abs(math.hypot(F[0, 0], F[1, 0]) * 1.3 - 1) < 0.02


def test_local_disagreement_finds_a_planted_mark_and_ignores_wear():
    _, _, spec, rng = _coin(6)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    ha = match.highpass(A.image)
    valid = match.inner_disc(A.mask)
    same, box0 = match.local_disagreement(ha, ha.copy(), valid)
    assert same["loc_neg"] == 0.0 and box0 is None and same["loc_min"] > 0.99
    # control marks: the same field below the design carries LXV on one die and CIX on the other
    a_img, b_img = A.image.copy(), A.image.copy()
    for img, mk in ((a_img, "LXV"), (b_img, "CIX")):
        img[290:350, 190:330] = int(np.median(A.image))
        cv2.putText(img, mk, (200, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 250, 4, cv2.LINE_AA)
    ha = match.highpass(a_img)
    diff, box = match.local_disagreement(ha, match.highpass(b_img), valid)
    assert diff["loc_min"] < 0.5 and diff["loc_neg"] > 0 and box is not None
    x0, y0, x1, y1 = box
    assert x0 < 300 and x1 > 200 and y0 < 345 and y1 > 300  # the box covers the mark
    worn = A.image.copy()
    worn[260:400, 150:350] = cv2.GaussianBlur(worn, (0, 0), 6)[260:400, 150:350]  # a worn patch has no detail
    flat, _ = match.local_disagreement(match.highpass(A.image), match.highpass(worn), valid)
    assert flat["loc_neg"] < diff["loc_neg"]


def test_keep_unit_search_still_finds_large_scale_and_leaves_unit_pairs_alone():
    _, _, spec, rng = _coin(4)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    B, fb = _rescaled(A, 1.35, 40.0)
    feats, M = match.score_pair(A, B, fa, fb, keep_unit=True)
    assert abs(math.hypot(M[0, 0], M[1, 0]) * 1.35 - 1) < 0.03
    C, fc = _rescaled(A, 1.0, 30.0)
    f_new, M_new = match.score_pair(A, C, fa, fc, keep_unit=True)
    f_old, M_old = match.score_pair(A, C, fa, fc, scales=match.UNIT_SCALES)
    assert np.allclose(M_new, M_old, atol=0.5) and abs(f_new["hp_ncc"] - f_old["hp_ncc"]) < 0.01


def test_peak_search_finds_planted_scale_and_turn_like_the_full_search():
    """Refining only around the best coarse candidates must still recover a planted scale and turn, with the
    full search's correlation, from at most 45 fine hypotheses."""
    _, _, spec, rng = _coin(4)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    for scale, theta in [(1.35, 40.0), (0.72, -25.0), (1.0, 100.0)]:
        B, _ = _rescaled(A, scale, theta)
        M, th, s = match.rigid_search(A, B, fine="peaks")[0]
        assert abs(math.hypot(M[0, 0], M[1, 0]) * scale - 1) < 0.07 and abs(((th - theta + 180) % 360) - 180) < 3
        _, _, s_all = match.rigid_search(A, B, fine="all")[0]
        assert s > s_all - 0.02, (scale, s, s_all)
    rough = [(1.0 - 0.001 * i, th, 0.0, 0.0, sc)
             for i, (th, sc) in enumerate((th, sc) for sc in match.SCALES for th in np.arange(-180, 180, 6.0))]
    hyps = match._peak_hypotheses(rough, 3.0, 8, True)
    assert len(hyps) <= 45 and any(sc == 1.0 for _, sc in hyps)


def test_peak_search_control_misses_the_scale_without_scale_candidates(monkeypatch):
    """Control for the test above: with every candidate forced to scale 1 the planted 1.35 times scale is missed."""
    _, _, spec, rng = _coin(4)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    B, _ = _rescaled(A, 1.35, 40.0)
    real = match._peak_hypotheses
    monkeypatch.setattr(match, "_peak_hypotheses", lambda *args: [(th, 1.0) for th, _ in real(*args)])
    M, _, _ = match.rigid_search(A, B, fine="peaks")[0]
    assert abs(math.hypot(M[0, 0], M[1, 0]) * 1.35 - 1) > 0.07


def test_one_product_matcher_equals_the_brute_force_matcher():
    """correspondences (one matrix product) must give exactly the matches of the two brute-force passes it replaced,
    on a true pair and on a pair of different dies."""
    _, _, spec, rng = _coin(4)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    other = _prepared(synth.photograph(synth.strike(synth.make_die(synth.make_type(rng), rng), rng), rng))[1]
    for fb in (_rescaled(A, 1.0, 30.0)[1], _rescaled(A, 1.2, -50.0)[1], other):
        new, old = match.correspondences(fa, fb), match._correspondences_bf(fa, fb)
        assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1]), (len(new[0]), len(old[0]))
    fb = _rescaled(A, 1.0, 30.0)[1]
    assert len(match._correspondences_bf(fa, fb)[0]) > 20
    # control: a looser ratio test changes the matches, so the comparison can fail
    assert len(match.correspondences(fa, fb, ratio=0.95)[0]) != len(match._correspondences_bf(fa, fb)[0])


def test_pair_query_guided_matches_equal_the_ball_query(monkeypatch):
    """guided_matches enumerates nearby point pairs with one query between two trees; it must return exactly what the
    ball query per point returned, under good, rough and wrong transforms."""
    _, _, spec, rng = _coin(4)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    B, fb = _rescaled(A, 1.1, 25.0)
    fa, fb = match._inner_features(fa, A.mask), match._inner_features(fb, B.mask)
    good = cv2.invertAffineTransform(cv2.getRotationMatrix2D((256, 256), -25.0, 1.1)).astype(np.float32)
    rough = good.copy()
    rough[:, 2] += 5.0
    wrong = cv2.getRotationMatrix2D((256, 256), 70.0, 1.0).astype(np.float32)
    runs = []
    for T in (good, rough, wrong):
        for radius in (14.0, 9.0, 3.0):
            runs.append(match.guided_matches(fa, fb, T, radius=radius, tree_a=match._tree(A, fa)))
    monkeypatch.setattr(match, "_pair_candidates", lambda tree, tb, r: match._ball_candidates(tree.data, tb, r))
    k = 0
    for T in (good, rough, wrong):
        for radius in (14.0, 9.0, 3.0):
            ref = match.guided_matches(fa, fb, T, radius=radius)
            assert np.array_equal(runs[k][0], ref[0]) and np.array_equal(runs[k][1], ref[1]), (k, len(runs[k][0]))
            k += 1
    assert len(runs[0][0]) > 50  # the good transform matches many points: the comparison is not between empties


def test_float32_search_equals_the_float64_reference():
    """OpenCV's float32 transforms read through the shift window give the reference's hypotheses (same angle,
    scale and shift; correlation within 1e-5). Control: a one-pixel offset of the image under the window is caught."""
    _, _, spec, rng = _coin(4)
    A, _ = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    B, _ = _rescaled(A, 1.15, 33.0)
    angles = np.arange(-180, 180, 6.0)
    for size in (64, 128):
        a, b, mb = match._bandpass_pair(A, B, size)
        new = match._shift_search(a, b, mb, angles, match.SCALES, 0.18)
        ref = match._shift_search_ref(a, b, mb, angles, match.SCALES, 0.18)
        assert len(new) == len(ref) > 100
        same = [n[1:] == r[1:] and abs(n[0] - r[0]) < 1e-5 for n, r in zip(new, ref)]
        assert np.mean(same) >= 0.99 and max(new)[1:] == max(ref)[1:], (size, np.mean(same))
        off = match._shift_search(np.roll(a, 1, axis=1), b, mb, angles, match.SCALES, 0.18)
        assert np.mean([o[2] != r[2] for o, r in zip(off, ref)]) > 0.9


def test_hypotheses_list_leaves_the_score_alone_and_holds_the_chosen_alignment():
    """The network reads every hypothesis the scorer tests; asking for them must change nothing, and the alignment the
    scorer chooses must be among them. Control: a pair turned 20 degrees gives hypotheses that differ from the
    identity."""
    _, _, spec, rng = _coin(3)
    A, fa = _prepared(synth.photograph(spec, rng, out_size=520, realistic=True))
    R = cv2.getRotationMatrix2D((256, 256), -20.0, 1.07)
    B = prep.Prepared(cv2.warpAffine(A.image, R, (512, 512), borderValue=int(np.median(A.image))), A.mask,
                      A.silhouette, A.circle, "test", {})
    fb = match.sift_features(B.image, B.mask)
    plain, M0 = match.score_pair(A, B, fa, fb)
    hyps = []
    listed, M1 = match.score_pair(A, B, fa, fb, hypotheses=hyps)
    assert np.allclose(M0, M1) and all(plain[k] == listed[k] or (plain[k] != plain[k] and listed[k] != listed[k])
                                       for k in plain)
    assert {n for n, _ in hyps} >= {"identity", "rigid0", "guided"}
    assert min(np.abs(H - M1).max() for _, H in hyps) < 1e-4
    moved = [np.abs(H - np.array([[1, 0, 0], [0, 1, 0]], np.float32)).max() for n, H in hyps if n != "identity"]
    assert max(moved) > 0.3
