"""XFeat correspondences, a second source of point evidence (Potje et al., CVPR 2024). XFeat was designed for fast
matching on a CPU. Its network and weights are bundled in diestudy.xfeat (Apache-2.0); torch is the only extra
requirement (pip install "diestudy[xfeat]"). Features are cached beside the image cache as <key>.xf.npz: keypoints
and unit descriptors inside the coin, rim excluded as for RootSIFT.

On RRDP archive plates, adding XFeat's correspondences to the link model raised held-out ROC AUC from 0.920 to 0.946
(obverse) and 0.871 to 0.932 (reverse).
"""
import functools
import math
import os

import numpy as np
from joblib import Parallel, delayed

from . import batch, match

TOP_K = 1024
MIN_COSSIM = 0.5


def available():
    """True when torch can be imported, so XFeat features can be computed."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def model():
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)  # one thread per worker: pools are sized to the cores
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set in this process
        pass
    threadpool_limits(1)
    from .xfeat import XFeat
    return XFeat(top_k=TOP_K)


def features(P, top_k=TOP_K):
    from .xfeat import keypoints
    kp, des = keypoints(P.image, model(), top_k)
    h, w = P.mask.shape
    r = math.sqrt((P.mask > 0).sum() / math.pi)
    keep = np.hypot(kp[:, 0] - w / 2.0, kp[:, 1] - h / 2.0) < 0.92 * r
    return kp[keep], des[keep]


def _path(cache_dir, key):
    return os.path.join(cache_dir, key + ".xf.npz")


def _prepare_one(key, cache_dir):
    out = _path(cache_dir, key)
    if os.path.exists(out):
        return key, None
    try:
        P, _ = batch.load(cache_dir, key)
        kp, des = features(P)
        np.savez_compressed(out, kp=kp, des=des)
        return key, None
    except Exception as e:  # recorded, never silently dropped
        return key, "%s: %s" % (type(e).__name__, e)


def prepare_all(keys, cache_dir, n_jobs=1):
    batch.one_thread_per_worker(n_jobs)
    cache_dir = os.path.abspath(cache_dir)  # reused worker processes keep the folder they started in
    res = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_prepare_one)(k, cache_dir) for k in keys)
    errors = {k: e for k, e in res if e}
    if errors:
        raise RuntimeError("XFeat failed on %d images, first: %s" % (len(errors), next(iter(errors.values()))))
    return len(res)


@functools.lru_cache(maxsize=512)
def load(cache_dir, key):
    z = np.load(_path(cache_dir, key), allow_pickle=False)
    return z["kp"], z["des"]


def pair_features(A, B, fa, fb, min_cossim=MIN_COSSIM, thresh=4.0):
    """Mutual nearest neighbours of XFeat descriptors, a RANSAC similarity, and the fine-detail correlation after
    aligning with it (0 when there is no acceptable alignment: no evidence of agreement)."""
    kpa, da = fa
    kpb, db = fb
    out = {"xf_matches": 0, "xf_inliers": 0, "xf_ratio": 0.0, "xf_hp_ncc": 0.0}
    if len(da) < 5 or len(db) < 5:
        return out
    sim = da @ db.T
    m12, m21 = sim.argmax(1), sim.argmax(0)
    idx = np.arange(len(da))
    keep = (m21[m12] == idx) & (sim[idx, m12] > min_cossim)
    i, j = idx[keep], m12[keep]
    out["xf_matches"] = int(len(i))
    if len(i) < 4:
        return out
    M, inl = match.fit_similarity(kpa[i], kpb[j], thresh=thresh)
    n = int(inl.sum()) if M is not None else 0
    out.update({"xf_inliers": n, "xf_ratio": n / len(i)})
    if n >= 6 and match._scale_ok(M):
        out["xf_hp_ncc"] = float(match._measure(A, B, M.astype(np.float32))[2])
    return out
