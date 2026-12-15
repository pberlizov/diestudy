"""The aligned-pair network, a second opinion on each pair (the research's bars B22b to B28).

Coin B is warped into coin A's frame by an alignment, both are cropped to A's inner disc at 192 pixels with every
pixel outside the disc both coins share set to zero, and a residual network of 5.2 million weights reads the two
images and that mask as channels and gives a logit for "same die". Every alignment the scorer tests is scored; the
link model reads the logit at the chosen alignment and the highest over all of them (hmax), each the mean of two
networks.

The shipped networks (nets.json) are the archive networks: two seeds trained on RRDP archive photocopies of folds 1-4.
Their link model, link_archive_net.json, reads pass 1's 16 features with the networks' logit and hmax, fitted on
500,000 pairs of the same folds. The research scored every new collection with them (Nero, Corpus Nummorum and
HCR); diestudy.ranking's measured review rests on it. The networks run here on the CPU in float32; the research
ran them on the GPU in bfloat16, which moves logits by a few hundredths (bar B26: within 0.25 on 99 % of pairs).

The weights (21 MB each) are fetched with `diestudy weights fetch` (diestudy.weights) and checked against the
checksums in nets.json before loading. DIESTUDY_NET_DIR names another folder with its own nets.json, networks and
link model. torch is the only extra requirement (pip install "diestudy[deep]").
"""
import functools
import hashlib
import json
import os

import cv2
import numpy as np

R = int(os.environ.get("DIESTUDY_RES", "192"))  # pair image size; 384 only for bar B69's networks
NET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "net")
COLUMNS = ["logit", "hmax"]


def net_dir():
    """Folder of the networks, nets.json and the print link model that reads them."""
    return os.environ.get("DIESTUDY_NET_DIR") or NET_DIR
_RING = np.array([[256 + 200 * np.cos(t), 256 + 200 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 12, False)] +
                 [[256.0, 256.0]])


def crop_pair(A, Am, B, Bm, M, res=R):
    """A, B: prepared images; Am, Bm: their inner discs; M warps B into A's frame. Returns uint8 (3, res, res):
    A, warped B and the mask of the disc both coins share, cropped to A's inner disc."""
    h, w = A.shape
    Bw = cv2.warpAffine(B, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    Bmw = cv2.warpAffine(Bm, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    valid = (Am > 0) & (Bmw > 0)
    r = int(np.sqrt((Am > 0).sum() / np.pi)) + 1
    cy, cx = h // 2, w // 2
    sl = (slice(max(0, cy - r), cy + r), slice(max(0, cx - r), cx + r))
    layers = (np.where(valid, A, 0), np.where(valid, Bw, 0), valid.astype(np.uint8) * 255)
    return np.stack([cv2.resize(x[sl].astype(np.uint8), (res, res), interpolation=cv2.INTER_AREA) for x in layers])


def distinct(hyps, tol=2.0):
    """Alignment hypotheses without repeats: two transforms count as one when they move points of the coin by at
    most tol pixels."""
    out = []
    for name, M in hyps:
        P = _RING @ M[:, :2].T + M[:, 2]
        if all(np.abs(P - Q).max() > tol for _, _, Q in out):
            out.append((name, M, P))
    return [(n, M) for n, M, _ in out]


def manifest(folder=None):
    path = os.path.join(folder or net_dir(), "nets.json")
    return json.load(open(path)) if os.path.exists(path) else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def available(folder=None):
    """True when torch imports and nets.json, every network it lists and the print link model are present."""
    folder = folder or net_dir()
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    m = manifest(folder)
    return bool(m) and all(net_file(folder, n["file"]) for n in m["networks"]) and \
        os.path.exists(os.path.join(folder, m.get("link_model", "link_archive_net.json")))


def net_file(folder, name):
    """A network's file: in folder, or (for the shipped nets.json) in the weights folder (diestudy.weights)."""
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return path
    if os.path.abspath(folder) == os.path.abspath(NET_DIR):
        from . import weights
        return weights.locate("net", name)
    return None


def version(folder=None):
    """Short fingerprint of the weights in use, for the scorer version (scores of other weights are never reused)."""
    return hashlib.sha1("".join(n["sha256"] for n in manifest(folder)["networks"]).encode()).hexdigest()[:8]


def networks(folder=None):
    """The networks of nets.json, each checked against its checksum before loading (once per process). Inside a
    scoring pool torch takes its thread count from the pool's workers (batch.one_thread_per_worker)."""
    return _networks(os.path.abspath(folder or net_dir()))


@functools.lru_cache(maxsize=2)
def _networks(folder):
    from . import verify_net
    m = manifest(folder)
    if not m:
        raise FileNotFoundError("no networks: %s is missing" % os.path.join(folder, "nets.json"))
    out = []
    for n in m["networks"]:
        path = net_file(folder, n["file"])
        if not path:
            raise FileNotFoundError("network %s is not here: run `diestudy weights fetch`" % n["file"])
        got = sha256(path)
        if got != n["sha256"]:
            raise ValueError("%s: checksum %s, expected %s; the file is not the network that was tested"
                             % (path, got[:12], n["sha256"][:12]))
        out.append(verify_net.load(path))
    return tuple(out)


def pair_features(A, B, M, hyps, nets=None):
    """logit: the networks' mean logit with B warped by the chosen alignment M; hmax: the mean over the networks of
    each network's highest logit over M and every distinct hypothesis (as the research's out-of-fold scoring combined them)."""
    from . import match, verify_net
    nets = nets or networks()
    Am, Bm = match.inner_disc(A.mask), match.inner_disc(B.mask)
    Ms = [np.asarray(M, np.float32)] + [np.asarray(H, np.float32) for _, H in distinct(hyps)]
    L = verify_net.logits(nets, np.stack([crop_pair(A.image, Am, B.image, Bm, H) for H in Ms]))
    return {"logit": float(L[:, 0].mean()), "hmax": float(L.max(1).mean())}
