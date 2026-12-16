"""From a folder of photographs to a manifest: `diestudy init FOLDER`.

Naming the files is the only preparation asked of the user. A side token ends the file name: obv, obverse, o, a,
av, vs or recto for the obverse; rev, reverse, r, b, rv, rs or verso for the reverse (separated by _ - . or a space,
in any case), and the rest of the name is the coin. A photograph holding both sides next to each other (as sale
catalogues print them) needs no token: it is split at the background gap between the two coins, obverse on the left
unless reverse_first. Subfolders name the type; files at the top level get type 'all'. Files that fit none of this
are listed for the user and left out.
"""
import os
import re

import cv2
import numpy as np
import pandas as pd

from . import prep

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
OBV = {"obv", "obverse", "o", "a", "av", "avers", "vs", "recto", "d", "droit"}
REV = {"rev", "reverse", "r", "b", "rv", "rs", "revers", "verso"}


def side_of(stem):
    """(coin, side) for a file name stem, or (stem, None) without a side token at its end."""
    parts = [p for p in re.split(r"[_\-.\s]+", stem) if p]
    if len(parts) >= 2:
        tok = parts[-1].lower()
        if tok in OBV:
            return "_".join(parts[:-1]), "obv"
        if tok in REV:
            return "_".join(parts[:-1]), "rev"
    return stem, None


def split_pair(gray, min_ratio=1.6):
    """Two coins side by side (or one above the other): split at the background gap nearest the middle.
    Returns (first, second) or None when the image does not hold two coins."""
    h, w = gray.shape
    horizontal = w >= min_ratio * h
    if not horizontal and h < min_ratio * w:
        return None
    img = gray if horizontal else gray.T
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    bg = float(np.median(border))
    spread = max(8.0, float(np.median(np.abs(border - bg))) * 4)
    fg = (np.abs(img.astype(np.float32) - bg) > spread).mean(axis=0)
    n = len(fg)
    lo, hi = int(0.35 * n), int(0.65 * n)
    cut = lo + int(np.argmin(cv2.GaussianBlur(fg[lo:hi].reshape(1, -1).astype(np.float32), (0, 0), 3).ravel()))
    a, b = img[:, :cut], img[:, cut:]
    return (a, b) if horizontal else (a.T, b.T)


def scan(folder, out_dir, reverse_first=False, profile="photo", write=True):
    """Manifest rows for every image under folder; two-sided photographs are split into out_dir/split.
    write=False (the start page's check of a folder) writes nothing and names the halves it would write.
    Returns (manifest, problems)."""
    rows, problems = [], []
    folder = os.path.abspath(folder)  # full paths in the manifest, so a rerun from another folder finds the images
    split_dir = os.path.abspath(os.path.join(out_dir or folder, "split"))
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel = os.path.relpath(root, folder)
        typ = "all" if rel == "." else rel.replace(os.sep, "/")
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in IMAGE_EXT or f.startswith("."):
                continue
            path = os.path.join(root, f)
            coin, side = side_of(stem)
            if side:
                rows.append({"image": path, "coin": coin, "side": side, "type": typ})
                continue
            try:
                gray = prep.load_gray(path)
            except ValueError:
                gray = None
            if gray is None:
                problems.append((path, "unreadable image"))
                continue
            halves = split_pair(gray)
            if halves is None:
                problems.append((path, "no side in the name (end it with _obv or _rev) and not a two-coin photograph"))
                continue
            if write:
                os.makedirs(split_dir, exist_ok=True)
            first, second = ("rev", "obv") if reverse_first else ("obv", "rev")
            for half, sd in zip(halves, (first, second)):
                p = os.path.join(split_dir, "%s_%s.png" % (re.sub(r"[^\w.-]+", "_", typ + "_" + stem), sd))
                if write:
                    prep.save_image(p, half)
                rows.append({"image": p, "coin": stem, "side": sd, "type": typ, "source_image": path})
    m = pd.DataFrame(rows, columns=["image", "coin", "side", "type", "source_image"])
    if len(m):
        m["coin"] = m["type"] + "/" + m["coin"].astype(str)
        dup = m.duplicated(["coin", "side"], keep=False)
        for r in m[dup].itertuples():
            problems.append((r.image, "a second %s image for coin %s (kept the first)" % (r.side, r.coin)))
        m = m.drop_duplicates(["coin", "side"])
        m["label"] = m.coin.str.split("/", n=1).str[-1]
        m["profile"] = profile
    return m, problems
