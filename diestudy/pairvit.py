"""Pair transformer: a pretrained DINOv2 encoder reads coin A and coin B (B warped into A's
frame by the pair's pass-1 transform, both masked to the disc they share, as crop_pair builds them), then joint
transformer layers attend across both coins' patch tokens and a head gives a logit for "same die".

The warp runs on the GPU from each coin's 512 x 512 prepared image, its two radii and the pair's 2x3 transform, and
reproduces diestudy.verify.crop_pair (checked against it when ported). Training augments the transform (a small
turn, scale and shift of B: alignment error), turns and mirrors the whole pair, and changes each coin's light.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

S = 512


def _norm_mat(n, device):
    """Pixel centre x (OpenCV) to grid_sample's normalized coordinate with align_corners=False: (2x + 1) / n - 1."""
    return torch.tensor([[2.0 / n, 0, 1.0 / n - 1], [0, 2.0 / n, 1.0 / n - 1], [0, 0, 1]], device=device)


def _full(m):
    """(N, 6) row-major 2x3 matrices to (N, 3, 3)."""
    out = torch.zeros(m.shape[0], 3, 3, device=m.device, dtype=torch.float32)
    out[:, :2, :] = m.view(-1, 2, 3)
    out[:, 2, 2] = 1
    return out


def similarity(n, turn, scale, dx, dy, flip, centre=S // 2):
    """(n, 3, 3) similarity transforms about the coin's centre (pixel S // 2, where prep centres the coin and
    inner_disc draws its circle): rotate by turn (radians), scale, mirror x where flip, then shift by (dx, dy)."""
    c, s = torch.cos(turn) * scale, torch.sin(turn) * scale
    fx = torch.where(flip, -1.0, 1.0)
    T = torch.zeros(n, 3, 3, device=turn.device)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c * fx, -s, s * fx, c
    T[:, 0, 2] = centre - (T[:, 0, 0] * centre + T[:, 0, 1] * centre) + dx
    T[:, 1, 2] = centre - (T[:, 1, 0] * centre + T[:, 1, 1] * centre) + dy
    T[:, 2, 2] = 1
    return T


def crop_batch(A, B, M, ra, rb, rcrop, res, G=None):
    """A, B: uint8 (N, S, S) on the device; M: (N, 6) crop_pair transforms (B into A's frame); ra, rb: inner-disc
    radii; rcrop: A's crop half-width; G: optional (N, 3, 3) extra transform applied to the whole pair in A's frame
    (augmentation). Returns float (N, 3, res, res): A, warped B (0..1, zero outside the shared disc) and the mask.

    Each output pixel p (in the res x res crop) maps to A's frame q = crop(p), then (with G) to q' = G^-1 q, A is
    sampled at q' and B at M^-1 q'. Masks are tested at the nearest pixel, as crop_pair's nearest-neighbour warp."""
    n, dev = A.shape[0], A.device
    # output pixel (i, j) of the res x res crop covers A's pixels [c - r, c + r): centre of output pixel k sits at
    # (c - r) + (k + 0.5) * (2r / res) - 0.5 in A's pixel coordinates (area resize of crop_pair; bilinear here)
    k = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) / res
    r = rcrop.float().view(n, 1)
    lo = (S // 2) - r
    xs = lo + k.view(1, res) * 2 * r - 0.5                                      # (n, res)
    X = xs.view(n, 1, res).expand(n, res, res)
    Y = xs.view(n, res, 1).expand(n, res, res)
    P = torch.stack([X, Y, torch.ones_like(X)], -1)                             # (n, res, res, 3) in A's frame
    if G is not None:
        P = torch.einsum("nij,nhwj->nhwi", torch.linalg.inv(G), P)
    Minv = torch.linalg.inv(_full(M))
    Q = torch.einsum("nij,nhwj->nhwi", Minv, P)                                 # B's frame
    def sample(img, pts):
        g = torch.stack([(2 * pts[..., 0] + 1) / S - 1, (2 * pts[..., 1] + 1) / S - 1], -1)
        return F.grid_sample(img.float().unsqueeze(1) / 255, g, mode="bilinear", padding_mode="zeros",
                             align_corners=False)[:, 0]
    a, b = sample(A, P), sample(B, Q)
    cA = S // 2
    inA = ((P[..., 0].round() - cA) ** 2 + (P[..., 1].round() - cA) ** 2) <= (ra.float().view(n, 1, 1) ** 2)
    inB = ((Q[..., 0].round() - cA) ** 2 + (Q[..., 1].round() - cA) ** 2) <= (rb.float().view(n, 1, 1) ** 2)
    m = (inA & inB).float()
    return torch.stack([a * m, b * m, m], 1)


def light(x, gen):
    """Per-image photometric change on (N, res, res) in 0..1: gamma, contrast, blur, noise."""
    n = x.shape[0]
    g = torch.exp(torch.empty(n, 1, 1, device=x.device).uniform_(math.log(0.7), math.log(1.4), generator=gen))
    x = x.clamp(1e-4, 1) ** g
    c = torch.empty(n, 1, 1, device=x.device).uniform_(0.75, 1.3, generator=gen)
    mu = x.mean((1, 2), keepdim=True)
    x = (x - mu) * c + mu
    sig = torch.empty(n, device=x.device).uniform_(0, 1.4, generator=gen)
    k = torch.arange(-4, 5, device=x.device, dtype=torch.float32)
    w = torch.exp(-(k.view(1, -1) ** 2) / (2 * sig.view(-1, 1).clamp(min=1e-3) ** 2))
    w = w / w.sum(1, keepdim=True)
    xb = F.conv2d(F.pad(x.unsqueeze(0), (4, 4, 0, 0), mode="replicate"), w.view(n, 1, 1, 9), groups=n)
    xb = F.conv2d(F.pad(xb, (0, 0, 4, 4), mode="replicate"), w.view(n, 1, 9, 1), groups=n)[0]
    x = torch.where(sig.view(-1, 1, 1) > 0.3, xb, x)
    x = x + torch.randn(x.shape, device=x.device, generator=gen) * torch.empty(n, 1, 1, device=x.device).uniform_(
        0, 0.03, generator=gen)
    return x.clamp(0, 1)


def standardize(x, m):
    """x, m: (N, res, res). Zero mean and unit spread inside the mask, zero outside (as verify_net.normalize)."""
    k = m.sum((1, 2), keepdim=True).clamp(min=1)
    mu = (x * m).sum((1, 2), keepdim=True) / k
    sd = (((x - mu) ** 2) * m).sum((1, 2), keepdim=True).div(k).sqrt().clamp(min=1e-3)
    return ((x - mu) / sd * m).clamp(-4, 4)


class PairViT(nn.Module):
    """DINOv2 ViT-B/14 (with registers) on each coin, then `fuse` joint layers over both coins' patch tokens."""

    def __init__(self, res=448, fuse=4, backbone="vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True):
        super().__init__()
        import timm
        self.enc = timm.create_model(backbone, pretrained=pretrained, img_size=res, num_classes=0)
        d = self.enc.embed_dim
        self.res, self.grid = res, res // 14
        self.n_prefix = self.enc.num_prefix_tokens
        self.side = nn.Parameter(torch.zeros(2, d))
        self.pos = nn.Parameter(torch.zeros(1, self.grid * self.grid, d))
        self.valid = nn.Linear(1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.side, std=0.02)
        layer = nn.TransformerEncoderLayer(d, 12, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.fuse = nn.TransformerEncoder(layer, fuse, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def tokens(self, x):
        """x: (N, res, res) standardized gray -> (N, grid*grid, d) patch tokens of the encoder's last layer."""
        t = self.enc.forward_features(x.unsqueeze(1).expand(-1, 3, -1, -1))
        return t[:, self.n_prefix:]

    def forward(self, ab):
        """ab: (N, 3, res, res) from crop_batch (A, B, mask). Returns (N,) logits."""
        a, b, m = ab[:, 0], ab[:, 1], ab[:, 2]
        n = a.shape[0]
        t = self.tokens(torch.cat([standardize(a, m), standardize(b, m)]))
        ta, tb = t[:n], t[n:]
        v = F.avg_pool2d(m.unsqueeze(1), 14).flatten(1).unsqueeze(-1)           # share of each patch inside the mask
        ta = ta + self.side[0] + self.pos + self.valid(v)
        tb = tb + self.side[1] + self.pos + self.valid(v)
        z = self.fuse(torch.cat([self.cls.expand(n, -1, -1), ta, tb], 1))
        return self.head(self.norm(z[:, 0])).squeeze(1)
