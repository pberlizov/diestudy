"""Pair scoring: local features, geometric verification, alignment and image similarity.

For two prepared sides A and B the scorer finds RootSIFT correspondences (ratio test plus mutual check),
fits a similarity transform with RANSAC, warps B onto A and measures:
- the SSIM-derived distance of ACCADIL (mean over the coin of sqrt(2 - l - c*s), a metric),
- normalised cross-correlation over the overlap,
- inlier count and ratio, transform scale and rotation,
- silhouette overlap after alignment (high for two photographs of one coin, lower for two coins of one die).
"""
import math

import cv2
import numpy as np

C1 = (0.01 * 255) ** 2
C2 = (0.03 * 255) ** 2

FEATURE_NAMES = ["n_good", "n_inliers", "inlier_ratio", "ssim_dist", "cs_mean", "ncc", "overlap",
                 "log_scale", "rot_deg", "sil_iou", "aligned"]


def sift_features(img, mask, nfeatures=2500):
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.02)
    kp, des = sift.detectAndCompute(img, mask)
    if des is None or len(kp) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32)
    des = des / (np.abs(des).sum(1, keepdims=True) + 1e-7)
    des = np.sqrt(des).astype(np.float32)
    pts = np.array([[k.pt[0], k.pt[1], k.size, k.angle] for k in kp], np.float32)
    return pts, des


def correspondences(f1, f2, ratio=0.8):
    """Ratio test plus mutual check, from one matrix product: the two nearest B descriptors of each A descriptor and
    the nearest A descriptor of each B descriptor, by squared L2 distance |a|^2 + |b|^2 - 2 a.b. Same matches as two
    brute-force passes (_correspondences_bf) up to float rounding, at a fraction of the cost."""
    p1, d1 = f1
    p2, d2 = f2
    if len(d1) < 5 or len(d2) < 5:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    n1 = np.einsum("ij,ij->i", d1, d1)
    n2 = np.einsum("ij,ij->i", d2, d2)
    D = n1[:, None] + n2[None, :] - 2.0 * (d1 @ d2.T)  # float32 squared distances
    rows = np.arange(len(d1))
    j1 = D.argmin(1)
    best = D[rows, j1]
    D[rows, j1] = np.inf
    second = D.min(1)
    D[rows, j1] = best
    back = D.argmin(0)
    dist1 = np.sqrt(np.maximum(best, 0))
    dist2 = np.sqrt(np.maximum(second, 0))
    keep = (dist1 < ratio * dist2) & (back[j1] == rows)
    return p1[rows[keep], :2], p2[j1[keep], :2]


def _correspondences_bf(f1, f2, ratio=0.8):
    """The original two-pass brute-force matcher, kept as the reference for correspondences."""
    p1, d1 = f1
    p2, d2 = f2
    if len(d1) < 5 or len(d2) < 5:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(d1, d2, k=2)
    back = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance
            and back.get(m[0].trainIdx) == m[0].queryIdx]
    if not good:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    a = p1[[m.queryIdx for m in good], :2]
    b = p2[[m.trainIdx for m in good], :2]
    return a, b


def fit_similarity(a, b, thresh=4.0):
    """Similarity transform mapping B points onto A points; returns (A 2x3 or None, inlier mask)."""
    if len(a) < 4:
        return None, np.zeros(len(a), bool)
    M, inl = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC, ransacReprojThreshold=thresh,
                                         maxIters=4000, confidence=0.999, refineIters=20)
    if M is None:
        return None, np.zeros(len(a), bool)
    return M, inl.ravel().astype(bool)


def ssim_terms(a, b, valid, sigma=1.5):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    g = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    mu_a, mu_b = g(a), g(b)
    va = np.maximum(g(a * a) - mu_a ** 2, 0)
    vb = np.maximum(g(b * b) - mu_b ** 2, 0)
    cov = g(a * b) - mu_a * mu_b
    lum = (2 * mu_a * mu_b + C1) / (mu_a ** 2 + mu_b ** 2 + C1)
    cs = (2 * cov + C2) / (va + vb + C2)
    dist = np.sqrt(np.maximum(2.0 - lum - cs, 0))
    v = valid > 0
    if v.sum() < 100:
        return 2.0, 0.0
    return float(dist[v].mean()), float(cs[v].mean())


def ncc(a, b, valid):
    v = valid > 0
    if v.sum() < 100:
        return 0.0
    x = a[v].astype(np.float32)
    y = b[v].astype(np.float32)
    x -= x.mean()
    y -= y.mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum())) + 1e-6
    return float((x * y).sum() / den)


def iou(m1, m2):
    a, b = m1 > 0, m2 > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def highpass(img, sigma=6.0):
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigma)


def polar_rotation(A, B, size=256):
    """Rotation (degrees) taking B onto A, by circular cross-correlation of polar gradient images.
    Needs no feature matches; coins are centred and scaled alike after preparation."""
    def polar_grad(img):
        s = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        g = cv2.magnitude(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1))
        p = cv2.warpPolar(g, (96, 360), (size / 2, size / 2), size / 2 * 0.9, cv2.WARP_POLAR_LINEAR)
        p = p - p.mean(axis=0, keepdims=True)  # rows are angles, columns radii
        return p / (np.linalg.norm(p, axis=0, keepdims=True) + 1e-6)
    pa, pb = polar_grad(A.image), polar_grad(B.image)
    spec = np.fft.rfft(pa, axis=0) * np.conj(np.fft.rfft(pb, axis=0))
    corr = np.fft.irfft(spec, n=pa.shape[0], axis=0).sum(axis=1)
    shift = int(np.argmax(corr))
    return float(shift if shift <= 180 else shift - 360)


def bandpass(img, size=128, s1=1.0, s2=4.0):
    s = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(s, (0, 0), s1) - cv2.GaussianBlur(s, (0, 0), s2)


INNER = 0.86  # share of the coin radius used for alignment and similarity; the rim's lighting highlight is excluded


def inner_disc(mask, frac=INNER):
    """Shrink a disc mask to frac of its radius: the flan edge and its highlight say nothing about the die."""
    h, w = mask.shape
    r = np.sqrt((mask > 0).sum() / np.pi)
    out = np.zeros_like(mask)
    cv2.circle(out, (w // 2, h // 2), int(r * frac), 255, -1)
    return out


def memo(P, name, make):
    """An array that depends on one coin image only, computed once and kept on the image (read-only). An image takes
    part in some 50 pairs of its group, and batch.load hands the same object to every pair in a worker, so filters
    and masks are no longer rebuilt for each partner."""
    store = P.__dict__.setdefault("_memo", {})
    if name not in store:
        store[name] = make()
    return store[name]


def _inner(P):
    return memo(P, "inner", lambda: inner_disc(P.mask))


def _hp(P):
    return memo(P, "hp", lambda: highpass(P.image))


def rotation_search(A, B, size=128, coarse=3.0, fine=0.5, top=1):
    """Exhaustive rotation search: the angle whose rotated B band-pass image best correlates with A's.
    Low resolution and a band-pass filter keep the design and drop wear, corrosion and texture; the rim is
    left out because its lighting highlight otherwise dominates."""
    a = bandpass(A.image, size)
    b = bandpass(B.image, size)
    m = cv2.resize(inner_disc(A.mask), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    av = a[m] - a[m].mean()
    an = np.linalg.norm(av) + 1e-6
    c = (size / 2.0, size / 2.0)

    def corr(theta):
        R = cv2.getRotationMatrix2D(c, theta, 1.0)
        bv = cv2.warpAffine(b, R, (size, size), flags=cv2.INTER_LINEAR)[m]
        bv = bv - bv.mean()
        return float(av @ bv / (an * (np.linalg.norm(bv) + 1e-6)))

    angles = np.arange(-180, 180, coarse)
    scores = np.array([corr(t) for t in angles])
    peaks = []
    for i in np.argsort(-scores):
        t = float(angles[i])
        if all(abs(((t - p + 180) % 360) - 180) > 15 for p in peaks):
            peaks.append(t)
        if len(peaks) == top:
            break
    out = []
    for t0 in peaks:
        fine_angles = np.arange(t0 - coarse, t0 + coarse + 1e-9, fine)
        fs = [corr(t) for t in fine_angles]
        k = int(np.argmax(fs))
        out.append((float(fine_angles[k]), float(fs[k])))
    return out if top > 1 else out[0]


# Scale ratios searched between two sides. Archive cut-outs come off plates printed at many magnifications, and some
# are cropped inside the flan, so the same die can appear 1.5 times larger in one image than in another.
SCALES = tuple(round(1.108 ** k, 3) for k in range(-4, 5))  # 0.664 to 1.507
MAX_LOG_SCALE = math.log(1.6)


def _scale_ok(M):
    return M is not None and abs(math.log(max(math.hypot(M[0, 0], M[1, 0]), 1e-6))) <= MAX_LOG_SCALE


def _hypotheses(b, mb, angles, scales, pairs):
    """B's centred band-pass image under each (angle, scale), skipping those that leave too little of the coin."""
    size = b.shape[0]
    c = (size / 2.0, size / 2.0)
    mb8 = mb.astype(np.uint8)
    for th, sc in (pairs if pairs is not None else [(th, sc) for sc in scales for th in angles]):
        R = cv2.getRotationMatrix2D(c, float(th), float(sc))
        bt = cv2.warpAffine(b, R, (size, size), flags=cv2.INTER_LINEAR)
        mt = cv2.warpAffine(mb8, R, (size, size), flags=cv2.INTER_NEAREST) > 0
        if mt.sum() < 50 * (size / 128.0) ** 2:
            continue
        yield float(th), float(sc), np.where(mt, bt - bt[mt].mean(), 0).astype(np.float32)


def _shift_search(a, b, mb, angles, scales, max_shift, pairs=None):
    """For each (scale, angle): FFT cross-correlation of A's and the transformed B's band-pass images gives the best
    shift. pairs, a list of (angle, scale), replaces the full grid of angles and scales. Returns (score, angle, dx,
    dy, scale) tuples in pixels of this resolution. Each correlation uses OpenCV's float32 real transform and only the
    window of allowed shifts is read: five times faster than numpy's float64 batch (_shift_search_ref, the
    reference), with the same peaks up to float rounding."""
    size = a.shape[0]
    Fa = cv2.dft(a)
    na = float(np.linalg.norm(a)) + 1e-6
    lim = int(max_shift * size)
    win = np.ix_(*[np.r_[size - lim:size, 0:lim + 1]] * 2)  # shifts -lim..lim on each axis
    out = []
    for th, sc, s in _hypotheses(b, mb, angles, scales, pairs):
        cc = cv2.idft(cv2.mulSpectrums(Fa, cv2.dft(s), 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
        w = cc[win]
        k = int(w.argmax())
        dy, dx = divmod(k, 2 * lim + 1)
        out.append((float(w.flat[k]) / (na * (float(np.linalg.norm(s)) + 1e-6)), th, float(dx - lim), float(dy - lim),
                    sc))
    return out


def _shift_search_ref(a, b, mb, angles, scales, max_shift, pairs=None):
    """The search's correlations with numpy's float64 transforms of the whole batch: the reference for
    _shift_search."""
    Fa = np.fft.rfft2(a)
    na = float(np.linalg.norm(a)) + 1e-6
    lim = int(max_shift * a.shape[0])
    hyps = list(_hypotheses(b, mb, angles, scales, pairs))
    if not hyps:
        return []
    meta = [(th, sc) for th, sc, _ in hyps]
    S = np.stack([s for _, _, s in hyps])
    cc = np.fft.irfft2(Fa[None] * np.conj(np.fft.rfft2(S)), s=a.shape)
    cc = np.roll(np.roll(cc, lim, 1), lim, 2)[:, : 2 * lim + 1, : 2 * lim + 1]  # shifts in [-lim, lim]
    flat = cc.reshape(len(S), -1)
    k = flat.argmax(axis=1)
    peak = flat[np.arange(len(S)), k]
    dy, dx = np.unravel_index(k, cc.shape[1:])
    norms = np.linalg.norm(S.reshape(len(S), -1), axis=1) + 1e-6
    return [(float(peak[i] / (na * norms[i])), meta[i][0], float(dx[i] - lim), float(dy[i] - lim), meta[i][1])
            for i in range(len(S))]


def _bp(P, size):
    return memo(P, "bp%d" % size, lambda: bandpass(P.image, size, 1.0 * size / 128, 4.0 * size / 128))


def _small_mask(P, size):
    return memo(P, "m%d" % size, lambda: cv2.resize(_inner(P), (size, size), interpolation=cv2.INTER_NEAREST) > 0)


def _bandpass_pair(A, B, size):
    def centred():
        a, ma = _bp(A, size), _small_mask(A, size)
        return np.where(ma, a - a[ma].mean(), 0).astype(np.float32)
    return memo(A, "bpc%d" % size, centred), _bp(B, size), _small_mask(B, size)


FINE = "all"  # refinement after the coarse stage: "all" angles at the best scales, or "peaks" around the best candidates


def _peak_hypotheses(rough, coarse, peaks, include_unit):
    """(angle, scale) hypotheses for the fine stage: five angles around each of the best `peaks` distinct coarse
    candidates (and around the best at scale 1)."""
    rough = sorted(rough, reverse=True)
    chosen = []
    for s, th, dx, dy, sc in rough:
        if all(sc != c[1] or abs(((th - c[0] + 180) % 360) - 180) > 4 * coarse for c in chosen):
            chosen.append((th, sc))
        if len(chosen) == peaks:
            break
    unit = [h for h in rough if h[4] == 1.0]
    if include_unit and unit and (unit[0][1], 1.0) not in chosen:
        chosen.append((unit[0][1], 1.0))
    out = []
    for th0, sc in chosen:
        for d in (-2, -1, 0, 1, 2):
            th = ((th0 + d * coarse + 180) % 360) - 180
            if (th, sc) not in out:
                out.append((th, sc))
    return out


def rigid_search(A, B, size=128, coarse=3.0, top=3, max_shift=0.18, scales=SCALES, keep_scales=3, include_unit=True,
                 fine=None, peaks=8):
    """Rotation, scale and translation search: for each angle and scale, FFT cross-correlation of the band-pass
    images gives the best shift; the top distinct (angle, shift) hypotheses are returned as 2x3 matrices at full
    size, best first, with their normalised correlation.

    Coins are centred on their flans, but the die impression sits wherever the strike put it, often several percent
    of the radius off centre; a search over rotation alone misses those pairs. With more than three scales the search
    runs coarse to fine: every scale at half resolution and twice the angle step, then at full resolution either
    every angle at the best keep_scales scales (and 1.0 unless include_unit is False), fine='all', or five angles
    around each of the best `peaks` coarse candidates, fine='peaks'."""
    fine = fine or FINE
    pairs = None
    if len(scales) > 3:
        a2, b2, mb2 = _bandpass_pair(A, B, size // 2)
        rough = _shift_search(a2, b2, mb2, np.arange(-180, 180, 2 * coarse), scales, max_shift)
        if fine == "peaks":
            pairs = _peak_hypotheses(rough, coarse, peaks, include_unit)
        else:
            best = {}
            for s, th, dx, dy, sc in rough:
                best[sc] = max(best.get(sc, -1.0), s)
            scales = sorted(set(sorted(best, key=best.get, reverse=True)[:keep_scales]) |
                            ({1.0} if include_unit else set()))
    a, b, mb = _bandpass_pair(A, B, size)
    hyps = _shift_search(a, b, mb, np.arange(-180, 180, coarse), scales, max_shift, pairs=pairs)
    hyps.sort(reverse=True)
    picked = []
    for s, th, dx, dy, sc in hyps:
        if all(abs(((th - p[1] + 180) % 360) - 180) > 12 or math.hypot(dx - p[2], dy - p[3]) > 6 for p in picked):
            picked.append((s, th, dx, dy, sc))
        if len(picked) == top:
            break
    scale = A.image.shape[0] / size
    C = (A.image.shape[1] / 2.0, A.image.shape[0] / 2.0)
    out = []
    for s, th, dx, dy, sc in picked:
        M = cv2.getRotationMatrix2D(C, th, sc).astype(np.float32)
        M[0, 2] += dx * scale
        M[1, 2] += dy * scale
        out.append((M, th, s))
    return out


def compose(P, Q):
    """2x3 affine maps: P after Q."""
    return (np.vstack([P, [0, 0, 1]]) @ np.vstack([Q, [0, 0, 1]]))[:2].astype(np.float32)


def ecc_align(A, B, rot_deg, size=256, iters=80, init=None):
    """ECC refinement in high-pass space, initialised by a rotation about the centre or by init (B to A at full
    size). OpenCV's Euclidean ECC has no scale, so B is first rescaled about the centre by init's scale and the
    refinement runs on rotation and shift; the scale is put back afterwards.
    Returns a 2x3 matrix mapping B onto A at full size, or None if ECC does not converge."""
    s = A.image.shape[0] / size
    hp_small = lambda P: memo(P, "hp_%d" % size, lambda: cv2.resize(_hp(P), (size, size), interpolation=cv2.INTER_AREA))
    a, b = hp_small(A), hp_small(B)
    m = memo(A, "inner_%d" % size, lambda: cv2.resize(_inner(A), (size, size), interpolation=cv2.INTER_NEAREST))
    S = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    if init is not None:
        R = init.copy().astype(np.float32)
        R[:, 2] /= s
        k = math.hypot(R[0, 0], R[1, 0])
        if abs(k - 1) > 0.02:
            S = cv2.getRotationMatrix2D((size / 2, size / 2), 0.0, k).astype(np.float32)
            b = cv2.warpAffine(b, S, (size, size), flags=cv2.INTER_LINEAR)
            R = compose(R, cv2.invertAffineTransform(S))
    else:
        R = cv2.getRotationMatrix2D((size / 2, size / 2), rot_deg, 1.0).astype(np.float32)
    W = cv2.invertAffineTransform(R).astype(np.float32)  # ECC wants the inverse map
    try:
        _, W = cv2.findTransformECC(a, b, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5), m, 5)
    except cv2.error:
        return None
    F = compose(cv2.invertAffineTransform(W), S)
    F[:, 2] *= s
    return F.astype(np.float32)


def _inner_features(f, mask, frac=0.92):
    """Drop keypoints on the rim, where the lighting highlight and flan edge produce matches unrelated to the die."""
    pts, des = f
    if len(pts) == 0:
        return f
    h, w = mask.shape
    r = np.sqrt((mask > 0).sum() / np.pi)
    keep = np.hypot(pts[:, 0] - w / 2.0, pts[:, 1] - h / 2.0) < frac * r
    return pts[keep], des[keep]


def _ball_candidates(pa, tb, radius):
    """(A index, B index) of every point pair within radius, by A index then B index, from one ball query per A
    point: the reference for _pair_candidates."""
    import itertools
    from scipy.spatial import cKDTree
    near = cKDTree(tb).query_ball_point(pa[:, :2], r=radius)
    lens = np.fromiter(map(len, near), dtype=np.int64, count=len(near))
    ia = np.repeat(np.arange(len(near)), lens)
    return ia, np.fromiter(itertools.chain.from_iterable(near), dtype=np.int64, count=int(lens.sum()))


def _pair_candidates(tree_a, tb, radius):
    """The pairs of _ball_candidates in the same order, from one query between two trees: no list per point."""
    from scipy.spatial import cKDTree
    S = tree_a.sparse_distance_matrix(cKDTree(tb), radius, output_type="ndarray")
    o = np.lexsort((S["j"], S["i"]))
    return S["i"][o], S["j"][o]


def _tree(P, f):
    """cKDTree of an image's inner keypoints, built once per image (f: its inner features)."""
    from scipy.spatial import cKDTree
    return memo(P, "inner_tree", lambda: cKDTree(f[0][:, :2]))


def guided_matches(fa, fb, T, radius=14.0, ratio=0.9, tree_a=None):
    """Correspondences restricted to keypoints that land near each other under the coarse transform T (B -> A).
    Returns matched point arrays (A, B). Locality removes most ambiguity, so worn pairs keep their matches.
    tree_a: a cKDTree of A's points (score_pair builds it once per image)."""
    pa, da = fa
    pb, db = fb
    empty = np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    if len(da) < 5 or len(db) < 5:
        return empty
    if tree_a is None:
        from scipy.spatial import cKDTree
        tree_a = cKDTree(pa[:, :2])
    tb = (np.c_[pb[:, :2], np.ones(len(pb))] @ T.T).astype(np.float32)
    ia, jb = _pair_candidates(tree_a, tb, radius)
    total = len(ia)
    if total == 0:
        return empty
    # each candidate's place in its A point's list (B indices ascending), the tie-break of the ratio test
    first = np.flatnonzero(np.r_[True, ia[1:] != ia[:-1]])
    pos = np.arange(total) - np.repeat(first, np.diff(np.r_[first, total]))
    dist = 1.0 - np.einsum("ij,ij->i", db[jb], da[ia])  # RootSIFT vectors are unit length: 1 - cosine
    order = np.lexsort((pos, dist, ia))
    ia_s, jb_s, d_s = ia[order], jb[order], dist[order]
    start = np.flatnonzero(np.r_[True, ia_s[1:] != ia_s[:-1]])
    count = np.diff(np.r_[start, total])
    bi, bj, bd = ia_s[start], jb_s[start], d_s[start]  # each A point's nearest descriptor (first in the list on ties)
    second = np.where(count > 1, d_s[np.minimum(start + 1, total - 1)], np.inf)
    keep = ~((count > 1) & (bd > ratio * second))  # ratio test against the second nearest
    bi, bj, bd = bi[keep], bj[keep], bd[keep]
    if not len(bi):
        return empty
    # one-to-one: each B point keeps its closest A point (the earlier one on ties), in order of first appearance
    o = np.lexsort((bi, bd, bj))
    firsts = o[np.r_[True, bj[o][1:] != bj[o][:-1]]]
    _, first_pos = np.unique(bj, return_index=True)
    chosen = firsts[np.argsort(first_pos, kind="stable")]
    return pa[bi[chosen], :2], pb[bj[chosen], :2]


def patch_agreement(a, b, valid, grid=8, thresh=0.3):
    """Share of coin patches whose fine detail correlates above thresh. Wear confined to some areas lowers it little."""
    h, w = a.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    good = tot = 0
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            v = valid[y0:y1, x0:x1] > 0
            if v.mean() < 0.6:
                continue
            tot += 1
            x = a[y0:y1, x0:x1][v]
            y = b[y0:y1, x0:x1][v]
            x = x - x.mean()
            y = y - y.mean()
            c = float((x * y).sum() / (math.sqrt(float((x * x).sum() * (y * y).sum())) + 1e-6))
            good += c > thresh
    return good / tot if tot else 0.0


def _measure(A, B, M):
    size = A.image.shape[1], A.image.shape[0]
    Bw = cv2.warpAffine(B.image, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
    Bm = cv2.warpAffine(_inner(B), M, size, flags=cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.bitwise_and(_inner(A), Bm)
    return Bw, valid, ncc(_hp(A), highpass(Bw), valid)


def local_disagreement(a, b, valid, grid=16, q=0.4, neg=0.1):
    """Windows of fine detail that disagree after alignment. A control mark or a recut letter shows as a compact
    region whose detail decorrelates while the rest of the coin agrees. Only windows with detail in both images
    count, so an area worn flat on one coin is not read as disagreement.
    Returns the features (second-lowest window correlation, share of detail windows below neg, largest connected
    group of such windows as a share of detail windows) and the pixel box (x0, y0, x1, y1) of that group or None."""
    h, w = a.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    C = np.full((grid, grid), np.nan)
    Ea, Eb = np.zeros((grid, grid)), np.zeros((grid, grid))
    for i, (y0, y1) in enumerate(zip(ys[:-1], ys[1:])):
        for j, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            v = valid[y0:y1, x0:x1] > 0
            if v.mean() < 0.6:
                continue
            x = a[y0:y1, x0:x1][v].astype(np.float64)
            y = b[y0:y1, x0:x1][v].astype(np.float64)
            x, y = x - x.mean(), y - y.mean()
            Ea[i, j], Eb[i, j] = math.sqrt(float((x * x).mean())), math.sqrt(float((y * y).mean()))
            C[i, j] = float((x * y).sum() / (math.sqrt(float((x * x).sum() * (y * y).sum())) + 1e-6))
    ok = ~np.isnan(C)
    empty = {"loc_min": 0.0, "loc_neg": 0.0, "loc_blob": 0.0}
    if ok.sum() < 8:
        return empty, None
    det = ok & (Ea >= np.quantile(Ea[ok], q)) & (Eb >= np.quantile(Eb[ok], q))
    if det.sum() < 4:
        return empty, None
    c = np.sort(C[det])
    bad = (det & (C < neg)).astype(np.uint8)
    n, lab = cv2.connectedComponents(bad, connectivity=4)
    box, blob = None, 0
    for k in range(1, n):
        cells = np.argwhere(lab == k)
        if len(cells) > blob:
            blob = len(cells)
            (i0, j0), (i1, j1) = cells.min(0), cells.max(0)
            box = (int(xs[j0]), int(ys[i0]), int(xs[j1 + 1]), int(ys[i1 + 1]))
    return {"loc_min": float(c[1]), "loc_neg": float(bad.sum() / det.sum()), "loc_blob": float(blob / det.sum())}, box


UNIT_SCALES = (0.92, 1.0, 1.08)


def score_pair(A, B, fa, fb, min_inliers=6, scales=SCALES, keep_unit=False, fine=None, hypotheses=None):
    """A, B: Prepared objects; fa, fb: (points, descriptors). Returns (feature dict, 2x3 transform).

    Alignment hypotheses (feature RANSAC, the rotation-scale-shift search, ECC refinement, identity) are each tested
    by guided point matching; the hypothesis with most points agreeing wins and is refined. Scores of fine-detail
    agreement are then measured on the aligned pair. keep_unit: the three hypotheses of the search near scale 1
    (0.92 to 1.08) are always kept and the two best at other scales added, so the wide scales cannot crowd out the
    usual alignment. hypotheses: a list that receives (name, transform) for every hypothesis tested, the guided
    refinement included; nothing else changes."""
    fa = memo(A, "inner_features", lambda: _inner_features(fa, A.mask))
    fb = memo(B, "inner_features", lambda: _inner_features(fb, B.mask))
    a, b = correspondences(fa, fb)
    M_feat, inl = fit_similarity(a, b)
    n_good = int(len(a))
    n_in = int(inl.sum())
    out = {"n_good": n_good, "n_inliers": n_in, "inlier_ratio": n_in / n_good if n_good else 0.0}
    candidates = []
    if M_feat is not None and n_in >= min_inliers and _scale_ok(M_feat):
        candidates.append(("features", M_feat.astype(np.float32)))
    if keep_unit:
        hyps = rigid_search(A, B, top=3, scales=UNIT_SCALES)
        wide = [s for s in scales if not UNIT_SCALES[0] <= s <= UNIT_SCALES[-1]]
        extra = rigid_search(A, B, top=2, scales=wide, include_unit=False, fine=fine) if wide else []
    else:
        hyps, extra = rigid_search(A, B, top=3, scales=scales, fine=fine), []
    rot, rot_corr = hyps[0][1], hyps[0][2]
    for k, (M, t, s) in enumerate(hyps):
        candidates.append(("rigid%d" % k, M))
    for k, (M, t, s) in enumerate(extra):
        candidates.append(("rigidw%d" % k, M))
    M_ecc = ecc_align(A, B, rot, init=hyps[0][0])
    if M_ecc is not None:
        candidates.append(("ecc", M_ecc))
    candidates.append(("identity", np.array([[1, 0, 0], [0, 1, 0]], np.float32)))
    best = None
    for name, M in candidates:
        Bw, valid, h = _measure(A, B, M)
        if best is None or h > best[3]:
            best = (name, M, Bw, h, valid)
    coarse_name = best[0]
    # point-level test: guided matching under every coarse hypothesis; the one with most tight inliers wins.
    # A wrong rotation leaves few points in agreement, the right one many, even on a worn coin.
    g_best, tree_a = None, _tree(A, fa)
    for name, M in candidates:
        ga, gb = guided_matches(fa, fb, M, tree_a=tree_a)
        M_g, inl_g = fit_similarity(ga, gb, thresh=3.0) if len(ga) >= 4 else (None, np.zeros(len(ga), bool))
        n_g = int(inl_g.sum())
        if not _scale_ok(M_g):
            n_g = 0
        if g_best is None or n_g > g_best[0]:
            g_best = (n_g, M_g, ga, gb, inl_g)
    n_g, M_g, ga, gb, inl_g = g_best
    # iterative refinement: the fitted similarity (which may change scale) seeds a tighter guided match
    for _ in range(2):
        if M_g is None or n_g < 4:
            break
        ga2, gb2 = guided_matches(fa, fb, M_g.astype(np.float32), radius=9.0, tree_a=tree_a)
        M2, inl2 = fit_similarity(ga2, gb2, thresh=3.0) if len(ga2) >= 4 else (None, np.zeros(len(ga2), bool))
        n2 = int(inl2.sum())
        if M2 is None or n2 <= n_g or not _scale_ok(M2):
            break
        n_g, M_g, ga, gb, inl_g = n2, M2, ga2, gb2, inl2
    resid = float("nan")
    if M_g is not None and n_g >= min_inliers:
        pts = np.c_[gb[inl_g], np.ones(n_g)] @ M_g.T
        resid = float(np.sqrt(((pts - ga[inl_g]) ** 2).sum(1).mean()))
        Bw, valid, h = _measure(A, B, M_g.astype(np.float32))
        if h >= best[3] - 0.02 or n_g >= 3 * max(1, int(inl.sum())):
            best = ("guided", M_g.astype(np.float32), Bw, h, valid)
    if hypotheses is not None:
        hypotheses.extend((n, np.asarray(H, np.float32)) for n, H in candidates)
        if M_g is not None and n_g >= min_inliers:
            hypotheses.append(("guided", M_g.astype(np.float32)))
    name, M, Bw, hp_ncc, valid = best
    Bs = cv2.warpAffine(B.silhouette, M, (A.image.shape[1], A.image.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
    sd, cs = ssim_terms(A.image, Bw, valid)
    scale = math.hypot(M[0, 0], M[1, 0])
    ha, hb = _hp(A), highpass(Bw)
    # specimen evidence, for telling two photographs of one coin from two coins of one die:
    # toning and patina (very low frequencies) and micro-texture such as scratches and pits (very high)
    bf = Bw.astype(np.float32)
    lf_a = memo(A, "lf", lambda: cv2.GaussianBlur(A.image.astype(np.float32), (0, 0), 14))
    lf_b = cv2.GaussianBlur(bf, (0, 0), 14)
    vh_a = memo(A, "vh", lambda: cv2.GaussianBlur(A.image.astype(np.float32), (0, 0), 0.7)
                - cv2.GaussianBlur(A.image.astype(np.float32), (0, 0), 1.6))
    vh_b = cv2.GaussianBlur(bf, (0, 0), 0.7) - cv2.GaussianBlur(bf, (0, 0), 1.6)
    out.update({"lf_ncc": ncc(lf_a, lf_b, valid), "vhf_ncc": ncc(vh_a, vh_b, valid)})
    out.update({
        "ssim_dist": sd, "cs_mean": cs, "ncc": ncc(A.image, Bw, valid), "hp_ncc": hp_ncc,
        "overlap": float((valid > 0).sum() / max(1, (A.mask > 0).sum())),
        "log_scale": float(abs(math.log(max(scale, 1e-6)))), "rot_deg": float(math.degrees(math.atan2(M[1, 0], M[0, 0]))),
        "sil_iou": iou(A.silhouette, Bs), "aligned": float(name != "identity"), "align": name, "coarse": coarse_name,
        "search_rot": rot, "search_corr": rot_corr,
        "g_matches": int(len(ga)), "g_inliers": n_g, "g_ratio": n_g / len(ga) if len(ga) else 0.0, "g_resid": resid,
        "patch_agree": patch_agreement(ha, hb, valid),
    })
    loc, box = local_disagreement(ha, hb, valid)
    out.update(loc)
    out["loc_box"] = "" if box is None else "%d,%d,%d,%d" % box
    return out, M
