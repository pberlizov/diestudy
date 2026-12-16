"""Candidate pairs for large corpora: compare every pair in small groups, and the nearest neighbours in big ones.

A die study of n coins has n(n-1)/2 pairs; past a few hundred coins per type that is too slow for full alignment.
Two ways to find the nearest neighbours: bag-of-visual-words retrieval on the RootSIFT descriptors already computed
(a vocabulary per group, TF-IDF histograms, cosine similarity), or a coarse alignment of every pair on 64-pixel
band-pass images (rotation, scale and shift, about a millisecond a pair), which still works on photocopies where
RootSIFT finds little. Top k per coin, kept if either side lists the other. Recall of true die pairs inside the
shortlist is measured wherever labels exist.
"""
import itertools

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from . import batch


def all_pairs(keys):
    # two coins whose photographs are the same file share one key; an image is never paired with itself
    keys = sorted(set(keys))
    return list(itertools.combinations(keys, 2))


def bow_vectors(keys, cache_dir, words=256, sample=200, seed=0):
    rng = np.random.default_rng(seed)
    descs = []
    for k in keys:
        _, (_, d) = batch.load(cache_dir, k)
        if len(d):
            descs.append(d[rng.choice(len(d), min(sample, len(d)), replace=False)])
    D = np.concatenate(descs)
    km = MiniBatchKMeans(n_clusters=min(words, max(8, len(D) // 20)), random_state=seed, n_init=3, batch_size=4096).fit(D)
    V = np.zeros((len(keys), km.n_clusters), np.float32)
    for i, k in enumerate(keys):
        _, (_, d) = batch.load(cache_dir, k)
        if len(d):
            V[i] = np.bincount(km.predict(d), minlength=km.n_clusters)
    idf = np.log((1 + len(keys)) / (1 + (V > 0).sum(0))) + 1
    V = np.sqrt(V) * idf
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    return V


def coarse_images(keys, cache_dir, size=64):
    """Band-pass images at low resolution inside the coin (rim excluded), zero mean, unit norm."""
    from . import match
    out = np.zeros((len(keys), size, size), np.float32)
    for i, k in enumerate(keys):
        P, _ = batch.load(cache_dir, k)
        b = match.bandpass(P.image, size, 0.5, 2.0)
        import cv2
        m = cv2.resize(match.inner_disc(P.mask), (size, size), interpolation=cv2.INTER_NEAREST) > 0
        b = np.where(m, b - b[m].mean(), 0).astype(np.float32)
        out[i] = b / (np.linalg.norm(b) + 1e-6)
    return out


def _coarse_rows(rows, imgs, angles, scales, max_shift):
    """For each image j in rows: its rotated and rescaled versions once, then the best FFT cross-correlation with
    every image i < j. Returns (i, j, score) lists."""
    import cv2
    cv2.setNumThreads(1)
    size = imgs.shape[1]
    lim = int(max_shift * size)
    F = np.fft.rfft2(imgs)
    c = (size / 2.0, size / 2.0)
    out_i, out_j, out_s = [], [], []
    for j in rows:
        if j == 0:
            continue
        rot = []
        for sc in scales:
            for th in angles:
                R = cv2.getRotationMatrix2D(c, float(th), float(sc))
                r = cv2.warpAffine(imgs[j], R, (size, size), flags=cv2.INTER_LINEAR)
                rot.append(r / (np.linalg.norm(r) + 1e-6))
        Fr = np.conj(np.fft.rfft2(np.array(rot)))  # (hyps, size, size // 2 + 1)
        for i in range(j):
            cc = np.fft.irfft2(F[i][None] * Fr, s=(size, size))
            cc = np.roll(np.roll(cc, lim, 1), lim, 2)[:, : 2 * lim + 1, : 2 * lim + 1]
            out_i.append(i)
            out_j.append(j)
            out_s.append(float(cc.max()))
    return out_i, out_j, out_s


def coarse_scores(keys, cache_dir, n_jobs=1, angle_step=8.0, scales=(0.8, 1.0, 1.25), max_shift=0.15, size=64):
    """Coarse alignment score of every pair: rotation, scale and shift search on 64-pixel band-pass images, about
    a millisecond a pair, so whole coinages can be screened before full scoring. Returns keys and a score matrix."""
    from joblib import Parallel, delayed
    keys = sorted(keys)
    batch.one_thread_per_worker(n_jobs)
    imgs = coarse_images(keys, cache_dir, size)
    angles = np.arange(-180, 180, angle_step)
    n = len(keys)
    order = list(range(n - 1, 0, -1))  # long rows first
    chunks = [order[w::max(1, n_jobs * 4)] for w in range(max(1, n_jobs * 4))]
    res = Parallel(n_jobs=n_jobs)(delayed(_coarse_rows)(ch, imgs, angles, scales, max_shift) for ch in chunks if ch)
    S = np.full((n, n), -1.0, np.float32)
    for ii, jj, ss in res:
        S[ii, jj] = ss
        S[jj, ii] = ss
    return keys, S


def _top_k_pairs(keys, S, k):
    np.fill_diagonal(S, -1)
    nn = np.argsort(-S, axis=1)[:, :k]
    pairs = set()
    for i, row in enumerate(nn):
        for j in row:
            a, b = keys[i], keys[j]
            pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


def coarse_shortlist(keys, cache_dir, k=40, n_jobs=1, full_below=250, with_scores=False):
    """Top k partners of each coin by coarse alignment score, kept if either side lists the other. with_scores: also
    return the sorted keys and the score matrix (None when every pair is listed)."""
    keys = sorted(set(keys))
    if len(keys) <= full_below:
        return (all_pairs(keys), keys, None) if with_scores else all_pairs(keys)
    keys, S = coarse_scores(keys, cache_dir, n_jobs)
    pairs = _top_k_pairs(keys, S.copy(), k)
    return (pairs, keys, S) if with_scores else pairs


def coarse_query(query, refs, cache_dir, k=80, full_below=250, angle_step=8.0, scales=(0.8, 1.0, 1.25),
                 max_shift=0.15, size=64):
    """The k reference coins closest to one new coin by the coarse screen (every one up to full_below): the
    shortlist of diestudy.identify, the same screen as coarse_shortlist read for a single row."""
    refs = sorted(refs)
    if len(refs) <= full_below:
        return refs
    imgs = coarse_images(refs + [query], cache_dir, size)
    ii, _, ss = _coarse_rows([len(refs)], imgs, np.arange(-180, 180, angle_step), scales, max_shift)
    return [refs[ii[o]] for o in np.argsort(-np.array(ss))[:k]]


def shortlist(keys, cache_dir, k=40, full_below=250):
    keys = sorted(keys)
    if len(keys) <= full_below:
        return all_pairs(keys)
    V = bow_vectors(keys, cache_dir)
    S = V @ V.T
    np.fill_diagonal(S, -1)
    nn = np.argsort(-S, axis=1)[:, :k]
    pairs = set()
    for i, row in enumerate(nn):
        for j in row:
            a, b = keys[i], keys[j]
            pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


def shortlist_recall(pairs, die_of):
    """Share of true same-die pairs that made the shortlist (needs labels), and two die-level measures: a coin
    needs only one die-mate in the shortlist to be grouped with its die, so 'coins_reached' is the share of coins
    with die-mates that keep at least one, and 'dies_whole' the share of dies (two or more coins) whose shortlisted
    true links still connect all their coins."""
    import networkx as nx
    keys = sorted({k for p in pairs for k in p} | set(die_of))
    by_die = {}
    for k in keys:
        if k in die_of:
            by_die.setdefault(die_of[k], []).append(k)
    true = {tuple(sorted(p)) for ks in by_die.values() for p in itertools.combinations(ks, 2)}
    got = {tuple(sorted(p)) for p in pairs}
    kept = true & got
    G = nx.Graph()
    G.add_edges_from(kept)
    multi = [ks for ks in by_die.values() if len(ks) > 1]
    mates = [k for ks in multi for k in ks]
    whole = sum(1 for ks in multi if all(k in G for k in ks) and nx.is_connected(G.subgraph(ks)))
    return {"true_pairs": len(true), "in_shortlist": len(kept), "recall": len(kept) / len(true) if true else 1.0,
            "shortlist": len(got), "coins_reached": sum(1 for k in mates if k in G) / len(mates) if mates else 1.0,
            "dies_whole": whole / len(multi) if multi else 1.0}
