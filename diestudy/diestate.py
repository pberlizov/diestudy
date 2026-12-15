"""Die states: the order in which the coins of one die were struck, read from the die's growing damage.

A die cracks and chips with use, and every coin struck afterwards carries the damage, so the damage a coin shows is
a superset of what earlier coins show. All coins of a die are aligned onto one reference (the pair transform, then
ECC at full resolution for sub-pixel agreement). Fine relief (a band-pass image) is compared pixel by pixel with the
other coins of the die: relief that stands out robustly, forms a connected structure and recurs on at least two
coins counts as damage, since photographic noise neither connects nor recurs. Coins are ordered by how much damage
they show, in cells of 4 pixels.

The order is trusted only if it is more nested than chance: the discrepancy of Brualdi and Sanderson (1999) is
compared with matrices of the same row and column sums drawn by the curveball algorithm (Strona et al. 2014), so a
noisy or worn photograph that stands out everywhere does not make an order by itself.
"""
import cv2
import numpy as np

from . import match


def refine(ref, P, M):
    """Sub-pixel alignment of P onto ref: ECC on high-pass images at full size, started at M; M if ECC fails."""
    F = match.ecc_align(ref, P, 0.0, size=ref.image.shape[0], iters=60, init=M)
    return M if F is None else F


def relief(P, M, ref_shape, s1=1.0, s2=3.0):
    """Band-pass relief magnitude of P warped onto the reference frame, lightly smoothed; NaN outside the coin."""
    h, w = ref_shape
    img = cv2.warpAffine(P.image, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(np.median(P.image))).astype(np.float32)
    mask = cv2.warpAffine(match.inner_disc(P.mask, 0.9), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    b = np.abs(cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), s2))
    b = cv2.GaussianBlur(b, (0, 0), 1.2)
    b /= np.median(b[mask]) + 1e-6
    return np.where(mask, b, np.nan)


def presence(R, z=3.0, min_size=12, cell=4, field_q=0.6):
    """R: coins x height x width relief. Damage on a coin: pixels of the field (away from the design's typical
    relief, the top 1 - field_q of the median) standing out robustly against the other coins, in connected
    structures of at least min_size pixels, in cells (cell x cell pixels) where at least two coins but not all show
    it. Returns a coins x cells 0/1 matrix of the cells kept."""
    ok = ~np.isnan(R).any(axis=0)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(R, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(R - med), axis=0) + 0.1
        Z = (R - med) / mad
    # the design's own relief changes with each photograph's light; damage is read in the field around it
    design = np.nan_to_num(med) > np.nanquantile(med, field_q)
    ok &= cv2.dilate(design.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    m, h, w = R.shape
    cells = []
    for i in range(m):
        x = ((Z[i] > z) & ok).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(x, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
        x = keep[lab]
        gh, gw = h // cell, w // cell
        cells.append(x[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).any(axis=(1, 3)).ravel())
    X = np.array(cells)
    cnt = X.sum(axis=0)
    return X[:, (cnt >= 2) & (cnt <= m - 1)].astype(np.uint8)


def discrepancy(X):
    """Brualdi-Sanderson discrepancy: ones that would have to move for the rows, sorted by their sums, to be
    perfectly nested."""
    order = np.argsort(-X.sum(axis=1), kind="stable")
    Y = X[order]
    c = Y.sum(axis=0)
    rows = np.arange(len(Y))[:, None]
    return int((Y * (rows >= c[None, :])).sum())


def curveball(X, rng, trades=None):
    """A random binary matrix with the same row and column sums (Strona et al. 2014)."""
    rows = [set(np.flatnonzero(r).tolist()) for r in X]
    n = len(rows)
    for _ in range(trades or 5 * n):
        i, j = rng.choice(n, 2, replace=False)
        a, b = rows[i] - rows[j], rows[j] - rows[i]
        if not a or not b:
            continue
        shared = rows[i] & rows[j]
        pool = list(a | b)
        rng.shuffle(pool)
        rows[i], rows[j] = shared | set(pool[:len(a)]), shared | set(pool[len(a):])
    out = np.zeros_like(X)
    for i, r in enumerate(rows):
        out[i, list(r)] = 1
    return out


def order_die(images, transforms, null=200, seed=0, z=3.0, refine_alignment=True):
    """images: Prepared coins of one die, the first being the reference; transforms: 2x3 maps onto it. Returns the
    striking order (indices, earliest first), each coin's damage (cells), the discrepancy, its null p-value (ties
    count half) and whether the order is supported (p < 0.05)."""
    ref = images[0]
    if refine_alignment:
        transforms = [transforms[0]] + [refine(ref, P, M) for P, M in zip(images[1:], transforms[1:])]
    R = np.stack([relief(P, M, ref.image.shape) for P, M in zip(images, transforms)])
    X = presence(R, z)
    damage = X.sum(axis=1)
    order = np.lexsort((np.arange(len(damage)), damage)).tolist()
    if X.shape[1] < 3:
        return {"order": order, "damage": damage.tolist(), "cells": int(X.shape[1]), "discrepancy": 0, "p": 1.0,
                "supported": False}
    obs = discrepancy(X)
    rng = np.random.default_rng(seed)
    nulls = np.array([discrepancy(curveball(X, rng)) for _ in range(null)])
    p = float((1 + (nulls < obs).sum() + 0.5 * (nulls == obs).sum()) / (1 + null))
    return {"order": order, "damage": damage.tolist(), "cells": int(X.shape[1]), "discrepancy": obs,
            "null_median": float(np.median(nulls)), "p": p, "supported": p < 0.05}
