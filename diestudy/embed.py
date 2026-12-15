"""Die embedding: one vector per coin side, close for sides struck by the same die.

DINOv2 ViT-S/14 with registers (Meta, Apache-2.0) reads the side's inner disc at 448 px, standardized inside the
disc; its class token and mean patch token are projected to 256 numbers of unit length. The vector is the mean over
the four quarter turns. The bundled weights were fine-tuned with a supervised contrastive loss on die-labelled
sides (diestudy/models/embed/README.md says on what). In a large set the embedding picks, for each side, the sides
pass 1 should score beyond its shortlist (diestudy.ranking.picks).

Needs torch and timm (pip install "diestudy[deep]"). Runs on the GPU when one is available (bfloat16, as trained),
else on the CPU in float32.
"""
import json
import math
import os

import numpy as np

from . import batch
from .match import INNER

S = 512  # side of the prepared image (diestudy.prep)
RES = 448
BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"
WEIGHTS = os.path.join(os.path.dirname(__file__), "models", "embed")


def radii(mask):
    """(r_inner, r_crop) of a prepared side: the inner disc's radius as diestudy.match.inner_disc draws it, and the
    half-width of the square that holds it (int(sqrt(area of the drawn disc / pi)) + 1, as crop_pair)."""
    r = np.sqrt((mask > 0).sum() / np.pi)
    ri = int(r * INNER)
    yy, xx = np.mgrid[:S, :S]
    area = int((((xx - S // 2) ** 2 + (yy - S // 2) ** 2) <= ri * ri).sum())
    return ri, int(np.sqrt(area / np.pi)) + 1


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def _model_class():
    torch, nn, F = _torch()

    class DieEmbed(nn.Module):
        def __init__(self, backbone=BACKBONE, res=RES, dim=256):
            super().__init__()
            import timm
            self.enc = timm.create_model(backbone, pretrained=False, img_size=res, num_classes=0)
            d = self.enc.embed_dim
            self.np = self.enc.num_prefix_tokens
            self.proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, dim))

        def forward(self, x, m):
            k = m.sum((1, 2), keepdim=True).clamp(min=1)
            mu = (x * m).sum((1, 2), keepdim=True) / k
            sd = (((x - mu) ** 2) * m).sum((1, 2), keepdim=True).div(k).sqrt().clamp(min=1e-3)
            z = ((x - mu) / sd * m).clamp(-4, 4)
            t = self.enc.forward_features(z.unsqueeze(1).expand(-1, 3, -1, -1))
            cls, patches = t[:, 0], t[:, self.np:]
            return F.normalize(self.proj(torch.cat([cls, patches.mean(1)], 1)), dim=1)

    return DieEmbed


def _turn(n, q, dev):
    """(n, 3, 3) rotation by q quarter turns about the prepared image's centre (pixel S // 2)."""
    torch = _torch()[0]
    th = torch.full((n,), q * math.pi / 2, device=dev)
    c, s = torch.cos(th), torch.sin(th)
    T = torch.zeros(n, 3, 3, device=dev)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    T[:, 0, 2] = S // 2 - (T[:, 0, 0] * (S // 2) + T[:, 0, 1] * (S // 2))
    T[:, 1, 2] = S // 2 - (T[:, 1, 0] * (S // 2) + T[:, 1, 1] * (S // 2))
    T[:, 2, 2] = 1
    return T


def crop(I, ra, rc, res=RES, G=None):
    """Sides' inner discs as (N, res, res) grey in 0..1 (zero outside the disc) and the disc masks, optionally
    turned by G. I: uint8 (N, S, S) prepared images; ra, rc: radii() per side."""
    torch, _, F = _torch()
    n, dev = I.shape[0], I.device
    k = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) / res
    r = rc.float().view(n, 1)
    xs = (S // 2) - r + k.view(1, res) * 2 * r - 0.5
    X, Y = xs.view(n, 1, res).expand(n, res, res), xs.view(n, res, 1).expand(n, res, res)
    P = torch.stack([X, Y, torch.ones_like(X)], -1)
    if G is not None:
        P = torch.einsum("nij,nhwj->nhwi", torch.linalg.inv(G), P)
    g = torch.stack([(2 * P[..., 0] + 1) / S - 1, (2 * P[..., 1] + 1) / S - 1], -1)
    a = F.grid_sample(I.float().unsqueeze(1) / 255, g, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    m = (((P[..., 0].round() - S // 2) ** 2 + (P[..., 1].round() - S // 2) ** 2) <= ra.float().view(n, 1, 1) ** 2)
    return a * m, m.float()


def card(folder=WEIGHTS):
    path = os.path.join(folder, "embed.json")
    return json.load(open(path)) if os.path.exists(path) else None


def available(folder=WEIGHTS):
    try:
        import timm  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    c = card(folder)
    return bool(c) and bool(_weights_file(folder, c["file"]))


def _weights_file(folder, name):
    """The embedding's file: in folder, or (for the shipped card) in the weights folder (diestudy.weights)."""
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return path
    if os.path.abspath(folder) == os.path.abspath(WEIGHTS):
        from . import weights
        return weights.locate("embed", name)
    return None


_LOADED = {}


def load(path=None, device=None):
    """The embedding network, checked against the checksum in embed.json (a file that differs is refused)."""
    torch = _torch()[0]
    from .verify import sha256
    c = card()
    shipped = path is None
    if shipped:
        path = _weights_file(WEIGHTS, c["file"]) if c else None
        if not path:
            raise FileNotFoundError("the die embedding's weights are not here: run `diestudy weights fetch`")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (os.path.abspath(path), str(dev))
    if key in _LOADED:
        return _LOADED[key]
    if shipped and sha256(path) != c["sha256"]:
        raise ValueError("%s does not match the checksum in embed.json; run `diestudy weights fetch`" % path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = _model_class()(res=int(ck.get("res", RES)))
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model = model.to(dev).eval()
    _LOADED[key] = model
    return model


def vectors(images, masks, model=None, batch_size=32):
    """Unit vectors (N, 256) of prepared sides: the mean over the four quarter turns, normalized.
    images: uint8 (N, S, S); masks: the prepared masks (for the radii)."""
    torch, _, F = _torch()
    model = model or load()
    dev = next(model.parameters()).device
    rr = np.array([radii(m) for m in masks], np.int64).reshape(-1, 2)
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch_size):
            I = torch.from_numpy(np.ascontiguousarray(np.asarray(images[s:s + batch_size], np.uint8))).to(dev)
            ra = torch.from_numpy(rr[s:s + batch_size, 0]).to(dev)
            rc = torch.from_numpy(rr[s:s + batch_size, 1]).to(dev)
            n, acc = len(I), 0
            for q in range(4):
                x, m = crop(I, ra, rc, RES, _turn(n, q, dev))
                if dev.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        acc = acc + model(x, m).float()
                else:
                    acc = acc + model(x, m)
            out.append(F.normalize(acc, dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 256), np.float32)


def side_vectors(keys, cache_dir, model=None, batch_size=32):
    """Unit vectors of cached sides (diestudy.batch's cache), in the order of keys."""
    imgs, masks = [], []
    for k in keys:
        P, _ = batch.load(cache_dir, k)
        if P.image.shape != (S, S):
            raise ValueError("%s: prepared image %s, expected %d x %d" % (k, P.image.shape, S, S))
        imgs.append(P.image)
        masks.append(P.mask)
    return vectors(np.stack(imgs) if imgs else np.zeros((0, S, S), np.uint8), masks, model, batch_size)
