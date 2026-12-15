"""diestudy.embed gives exactly the vectors of the research code it was ported from (kept in the private research
repository: emb_train.py embed, crop_one and DieEmbed, diestudy.pairvit.similarity, pt_pack.py radii), on the CPU."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from diestudy import embed  # noqa: E402
from diestudy.match import INNER  # noqa: E402

S = 512


# ---- frozen reference (research code at dd64d71) ----
def ref_radii(mask):
    r = np.sqrt((mask > 0).sum() / np.pi)
    ri = int(r * INNER)
    yy, xx = np.mgrid[:S, :S]
    area = int((((xx - S // 2) ** 2 + (yy - S // 2) ** 2) <= ri * ri).sum())
    return ri, int(np.sqrt(area / np.pi)) + 1


def ref_similarity(n, turn, scale, dx, dy, flip, centre=S // 2):
    c, s = torch.cos(turn) * scale, torch.sin(turn) * scale
    fx = torch.where(flip, -1.0, 1.0)
    T = torch.zeros(n, 3, 3, device=turn.device)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c * fx, -s, s * fx, c
    T[:, 0, 2] = centre - (T[:, 0, 0] * centre + T[:, 0, 1] * centre) + dx
    T[:, 1, 2] = centre - (T[:, 1, 0] * centre + T[:, 1, 1] * centre) + dy
    T[:, 2, 2] = 1
    return T


def ref_crop_one(I, ra, rc, res, G=None):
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


class RefDieEmbed(nn.Module):
    def __init__(self, backbone="vit_small_patch14_reg4_dinov2.lvd142m", res=448, dim=256, pretrained=False):
        super().__init__()
        import timm
        self.enc = timm.create_model(backbone, pretrained=pretrained, img_size=res, num_classes=0)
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


def ref_embed(model, I, ra, rc, rows, res, bs=128):
    dev = I.device
    out = []
    for s in range(0, len(rows), bs):
        it = torch.tensor(rows[s:s + bs], device=dev)
        n = len(it)
        acc = 0
        for q in range(4):
            G = ref_similarity(n, torch.full((n,), q * math.pi / 2, device=dev), torch.ones(n, device=dev),
                               torch.zeros(n, device=dev), torch.zeros(n, device=dev),
                               torch.zeros(n, dtype=torch.bool, device=dev))
            x, m = ref_crop_one(I[it], ra[it], rc[it], res, G)
            acc = acc + model(x, m).float()  # research: inside torch.autocast("cuda"), a no-op for CPU tensors
        out.append(F.normalize(acc, dim=1).cpu())
    return torch.cat(out).numpy()


def sides(n, seed):
    """Prepared-looking sides: a textured disc of random radius at the centre, its mask."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:S, :S]
    imgs, masks = [], []
    for _ in range(n):
        r = rng.uniform(150, 240)
        mask = (((xx - S // 2) ** 2 + (yy - S // 2) ** 2) <= r * r).astype(np.uint8) * 255
        img = (rng.random((S, S)) * 120 + 60 * np.sin(xx / rng.uniform(5, 30)) + 60).clip(0, 255).astype(np.uint8)
        imgs.append(np.where(mask > 0, img, 0).astype(np.uint8))
        masks.append(mask)
    return np.stack(imgs), masks


def test_radii_match_reference():
    _, masks = sides(6, 1)
    for m in masks:
        assert embed.radii(m) == ref_radii(m)


def test_turns_match_reference_similarity():
    n = 3
    for q in range(4):
        G = ref_similarity(n, torch.full((n,), q * math.pi / 2), torch.ones(n), torch.zeros(n), torch.zeros(n),
                           torch.zeros(n, dtype=torch.bool))
        assert torch.equal(embed._turn(n, q, torch.device("cpu")), G)


def test_vectors_match_reference_exactly():
    torch.manual_seed(0)
    ref = RefDieEmbed().eval()
    lib = embed._model_class()().eval()
    lib.load_state_dict(ref.state_dict())  # strict: the two definitions hold the same parameters
    imgs, masks = sides(3, 2)
    rr = np.array([ref_radii(m) for m in masks])
    I = torch.from_numpy(imgs)
    with torch.no_grad():
        want = ref_embed(ref, I, torch.from_numpy(rr[:, 0]), torch.from_numpy(rr[:, 1]), list(range(len(imgs))), 448)
    got = embed.vectors(imgs, masks, model=lib, batch_size=128)  # the research batch: the same kernels, bit for bit
    assert got.shape == (3, 256)
    assert np.array_equal(got, want)
    assert np.allclose(np.linalg.norm(got, axis=1), 1, atol=1e-5)
    # another batch size changes the CPU kernels' summation order only
    assert np.max(np.abs(embed.vectors(imgs, masks, model=lib, batch_size=2) - want)) < 1e-5


def test_turned_side_gives_nearly_the_same_vector():
    """The four-turn mean makes the vector (nearly) independent of a quarter turn of the photograph."""
    torch.manual_seed(1)
    lib = embed._model_class()().eval()
    imgs, masks = sides(1, 3)
    a = embed.vectors(imgs, masks, model=lib)
    b = embed.vectors(np.rot90(imgs, 1, axes=(1, 2)).copy(), [np.rot90(m).copy() for m in masks], model=lib)
    assert float(a[0] @ b[0]) > 0.99
