"""XFeat keypoints and descriptors (Potje, Cadar, Araujo, Martins, Nascimento: "XFeat: Accelerated Features for
Lightweight Image Matching", CVPR 2024), bundled for CPU inference.

model.py, interpolator.py and the weights xfeat.pt are copied from github.com/verlab/accelerated_features at
commit e92685f under the Apache License 2.0 (LICENSE in this folder). This file is a shortened inference wrapper
written for diestudy after that repository's modules/xfeat.py: keypoint detection and description only, with no
matching, training or downloads. The weights are checked against their SHA-256 and loaded with weights_only=True.
Needs torch (pip install "diestudy[xfeat]").
"""
import hashlib
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interpolator import InterpolateSparse2d
from .model import XFeatModel

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xfeat.pt")
SHA256 = "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"


class XFeat(nn.Module):
    def __init__(self, top_k=1024, detection_threshold=0.05, weights=WEIGHTS):
        super().__init__()
        with open(weights, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != SHA256:
                raise RuntimeError("the XFeat weights at %s do not match the bundled checksum" % weights)
        self.net = XFeatModel().eval()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.top_k = top_k
        self.detection_threshold = detection_threshold
        self.interpolator = InterpolateSparse2d("bicubic")

    @torch.inference_mode()
    def detectAndCompute(self, x, top_k=None, detection_threshold=None):
        """x: tensor (B, C, H, W). Returns per image a dict of 'keypoints' (N, 2) as (x, y) in input pixels,
        'scores' (N,) and unit 'descriptors' (N, 64)."""
        top_k = self.top_k if top_k is None else top_k
        detection_threshold = self.detection_threshold if detection_threshold is None else detection_threshold
        x, rh1, rw1 = self.preprocess_tensor(x)
        B, _, _H1, _W1 = x.shape
        M1, K1, H1 = self.net(x)
        M1 = F.normalize(M1, dim=1)
        K1h = self.get_kpts_heatmap(K1)
        mkpts = self.NMS(K1h, threshold=detection_threshold, kernel_size=5)
        _nearest = InterpolateSparse2d("nearest")
        _bilinear = InterpolateSparse2d("bilinear")
        scores = (_nearest(K1h, mkpts, _H1, _W1) * _bilinear(H1, mkpts, _H1, _W1)).squeeze(-1)
        scores[torch.all(mkpts == 0, dim=-1)] = -1
        idxs = torch.argsort(-scores)
        mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
        mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
        mkpts = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)
        scores = torch.gather(scores, -1, idxs)[:, :top_k]
        feats = F.normalize(self.interpolator(M1, mkpts, H=_H1, W=_W1), dim=-1)
        mkpts = mkpts * torch.tensor([rw1, rh1], device=mkpts.device).view(1, 1, -1)
        valid = scores > 0
        return [{"keypoints": mkpts[b][valid[b]], "scores": scores[b][valid[b]], "descriptors": feats[b][valid[b]]}
                for b in range(B)]

    def preprocess_tensor(self, x):
        """Resize to a multiple of 32 to avoid aliasing; returns the tensor and the scale factors."""
        x = x.float()
        H, W = x.shape[-2:]
        _H, _W = (H // 32) * 32, (W // 32) * 32
        x = F.interpolate(x, (_H, _W), mode="bilinear", align_corners=False)
        return x, H / _H, W / _W

    def get_kpts_heatmap(self, kpts, softmax_temp=1.0):
        scores = F.softmax(kpts * softmax_temp, 1)[:, :64]
        B, _, H, W = scores.shape
        heatmap = scores.permute(0, 2, 3, 1).reshape(B, H, W, 8, 8)
        return heatmap.permute(0, 1, 3, 2, 4).reshape(B, 1, H * 8, W * 8)

    def NMS(self, x, threshold=0.05, kernel_size=5):
        B, _, H, W = x.shape
        local_max = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)(x)
        pos = (x == local_max) & (x > threshold)
        pos_batched = [k.nonzero()[..., 1:].flip(-1) for k in pos]
        pad_val = max(len(p) for p in pos_batched)
        out = torch.zeros((B, pad_val, 2), dtype=torch.long, device=x.device)
        for b, p in enumerate(pos_batched):
            out[b, :len(p), :] = p
        return out


def keypoints(image, model, top_k=1024):
    """Keypoints (N, 2) and unit descriptors (N, 64) of a grayscale uint8 image, as float32 arrays."""
    x = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None]
    out = model.detectAndCompute(x, top_k=top_k)[0]
    return out["keypoints"].numpy().astype(np.float32), out["descriptors"].numpy().astype(np.float32)
