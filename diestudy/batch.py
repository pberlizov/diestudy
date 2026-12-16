"""Batch preparation, feature extraction and pair scoring with an on-disk cache and a process pool.

Cache layout (one file per image side): CACHE/<key>.npz holding image, mask, silhouette, circle, quality, and the
RootSIFT points and descriptors; the key hashes the image file's content, its profile and the preparation code.
Workers read the cache lazily, so pair jobs ship only ids, never pixels.
"""
import functools
import hashlib
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import match, prep


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def one_thread_per_worker(n_jobs):
    """Pools here run one process per core, so each worker must use one thread: a thread setting inherited from the
    shell multiplies by the worker count (torch opened 94 threads in each of 32 workers when OMP_NUM_THREADS named
    every core). Call before the first pool of the process: workers are spawned once and reused."""
    if n_jobs != 1:
        for v in THREAD_VARS:
            os.environ[v] = "1"


def _source_fingerprint(*objects):
    """Hash of the source code of modules or functions: results computed by other code are never reused."""
    import inspect
    h = hashlib.sha1()
    for o in objects:
        try:
            h.update(inspect.getsource(o).encode())
        except (OSError, TypeError):  # no source available: fall back to the package version
            from . import __version__
            h.update(__version__.encode())
    return h.hexdigest()[:10]


PREP_VERSION = _source_fingerprint(prep, match.sift_features)


def scorer_version(xfeat=False, net=False):
    """Fingerprint of the pair scorer (and of XFeat and the aligned-pair network when used): pair scores are reused
    only under the same one. The network part names its code and its weights."""
    from . import deep
    tag = _source_fingerprint(match, deep) + ("+xfeat" if xfeat else "")
    if net:
        from . import verify, verify_net
        tag += "+net%s%s" % (_source_fingerprint(verify, verify_net)[:6], verify.version())
    return tag


def file_digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(path, profile="photo"):
    """Key of a prepared image: its content, the profile and the preparation code. A photograph replaced under the
    same name is prepared again, an identical copy elsewhere is not, and a change to the preparation code starts a
    fresh cache entry."""
    tag = "%s|%s|%s" % (file_digest(path), profile, PREP_VERSION)
    return hashlib.sha1(tag.encode()).hexdigest()[:16]


def _prepare_one(path, cache_dir, size, nfeatures, profile="photo"):
    import cv2
    cv2.setNumThreads(1)
    key = cache_key(path, profile)
    out = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(out):
        return key, None
    try:
        P = prep.prepare(prep.load_gray(path), size=size, profile=profile)
        pts, des = match.sift_features(P.image, P.mask, nfeatures=nfeatures)
        np.savez_compressed(out, image=P.image, mask=P.mask, silhouette=P.silhouette, circle=np.array(P.circle),
                            method=P.method, quality=json.dumps(P.quality), pts=pts, des=des)
        return key, None
    except Exception as e:  # recorded, never silently dropped
        return key, "%s: %s" % (type(e).__name__, e)


def run_with_progress(tasks, n_jobs, label, total=None, every=0.1, on_result=None, quiet=False, **kw):
    """Parallel(n_jobs)(tasks) in order, printing 'label: done of total, about N min left' to stderr every tenth.
    total counts the units the tasks hold (pairs in chunks), for the message; each result is a list or a value.
    on_result is called with each result as it arrives."""
    import sys
    import time
    tasks = list(tasks)
    total = total or len(tasks)
    out, done, next_at, t0 = [], 0, every, time.time()
    for r in Parallel(n_jobs=n_jobs, return_as="generator", **kw)(tasks):
        out.append(r)
        if on_result is not None:
            on_result(r)
        done += len(r) if isinstance(r, list) else 1
        if not quiet and total >= 200 and done / total >= next_at:
            left = (time.time() - t0) / done * (total - done) / 60
            eta = ("done" if done >= total else "less than a minute left" if left < 1
                   else "%.0f minute%s left" % (left, "" if round(left) == 1 else "s"))
            sys.stderr.write("%s %s of %s, %s\n" % (label, format(done, ","), format(total, ","), eta))
            next_at += every
    return out


def prepare_all(paths, cache_dir, n_jobs=1, size=prep.SIZE, nfeatures=2500, profiles=None):
    """profiles: optional list aligned with paths ('photo' or 'print')."""
    one_thread_per_worker(n_jobs)
    os.makedirs(cache_dir, exist_ok=True)
    profiles = profiles or ["photo"] * len(paths)
    # absolute paths: reused worker processes keep the folder they started in, not this one
    cache_dir = os.path.abspath(cache_dir)
    res = run_with_progress((delayed(_prepare_one)(os.path.abspath(p), cache_dir, size, nfeatures, pr)
                             for p, pr in zip(paths, profiles)),
                            n_jobs, "Preparing images", batch_size=8)
    keys = {str(p): k for p, (k, _) in zip(paths, res)}
    errors = {str(p): e for p, (k, e) in zip(paths, res) if e}
    return keys, errors


@functools.lru_cache(maxsize=256)
def load(cache_dir, key):
    z = np.load(os.path.join(cache_dir, key + ".npz"), allow_pickle=False)
    P = prep.Prepared(z["image"], z["mask"], z["silhouette"], tuple(z["circle"]), str(z["method"]),
                      json.loads(str(z["quality"])))
    return P, (z["pts"], z["des"])


def quality_table(keys, cache_dir):
    rows = []
    for path, key in keys.items():
        P, f = load(cache_dir, key)
        q = dict(P.quality)
        q.update({"path": path, "key": key, "n_features": len(f[1]), "flags": ";".join(q.get("flags", []))})
        rows.append(q)
    return pd.DataFrame(rows)


def _score_chunk(chunk, cache_dir, xfeat=False, score_kw=None, net=False):
    import cv2
    cv2.setNumThreads(1)
    if xfeat:
        from . import deep
    if net:
        from . import verify
    out = []
    for ka, kb in chunk:
        A, fa = load(cache_dir, ka)
        B, fb = load(cache_dir, kb)
        hyps = [] if net else None
        feats, M = match.score_pair(A, B, fa, fb, hypotheses=hyps, **(score_kw or {}))
        if xfeat:
            feats.update(deep.pair_features(A, B, deep.load(cache_dir, ka), deep.load(cache_dir, kb)))
        if net:
            feats.update(verify.pair_features(A, B, M, hyps))
        feats["key_a"], feats["key_b"] = ka, kb
        feats["M"] = ",".join("%.6g" % v for v in M.ravel())
        out.append(feats)
    return out


def _write_part(parts, rows):
    """One finished chunk of pair scores, written whole (a file cut short by an interruption is never left as .csv)."""
    if not rows:
        return
    name = hashlib.sha1(("%s|%s" % (rows[0]["key_a"], rows[0]["key_b"])).encode()).hexdigest()[:12]
    tmp = os.path.join(parts, name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(parts, name + ".csv"))


def read_parts(parts, wanted):
    """Pair scores that an interrupted run wrote chunk by chunk (score_pairs with parts), restricted to the pairs
    wanted now; empty when there are none."""
    import glob
    frames = []
    for f in sorted(glob.glob(os.path.join(parts, "*.csv"))):
        try:
            frames.append(pd.read_csv(f))
        except (ValueError, OSError):  # unreadable: those pairs are scored again
            continue
    if not frames:
        return pd.DataFrame()
    old = pd.concat(frames, ignore_index=True).drop_duplicates(["key_a", "key_b"])
    keep = [(a, b) in wanted for a, b in zip(old.key_a, old.key_b)]
    return old[keep].reset_index(drop=True)


def score_pairs(pairs, cache_dir, n_jobs=1, chunk=150, xfeat=False, score_kw=None, progress=False, parts=None,
                net=False):
    """pairs: list of (key_a, key_b). Chunks keep the same first image together for cache hits. xfeat adds the
    XFeat correspondence features of diestudy.deep (its features must be prepared first); net adds the aligned-pair
    network's logit and hmax (diestudy.verify). parts: a folder where each finished chunk is written as it arrives,
    so an interrupted run loses only the chunks in flight (read_parts)."""
    one_thread_per_worker(n_jobs)
    pairs = sorted(pairs)
    chunks = [pairs[i:i + chunk] for i in range(0, len(pairs), chunk)]
    tasks = (delayed(_score_chunk)(c, cache_dir, xfeat, score_kw, net) for c in chunks)
    if parts:
        os.makedirs(parts, exist_ok=True)
    res = run_with_progress(tasks, n_jobs, "Comparing pairs", total=len(pairs), quiet=not progress,
                            on_result=functools.partial(_write_part, parts) if parts else None)
    return pd.DataFrame([r for part in res for r in part])
