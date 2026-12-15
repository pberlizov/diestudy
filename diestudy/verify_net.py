"""The aligned-pair network and its inference on the CPU (torch). Imported only when the network is used:
diestudy.verify holds everything that runs without torch.

The definitions below are the ones the weights were trained with (the training code imports them), so
the state dictionaries match.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
        self.c2, self.b2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)
        self.sc = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                                                         nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class Net(nn.Module):
    """Early fusion: the aligned images enter as channels, so the first layers compare them pixel by pixel."""

    def __init__(self, width=32):
        super().__init__()
        ch = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 5, 2, 2, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU())
        self.body = nn.Sequential(*[b for i in range(1, 5) for b in (Block(ch[i - 1], ch[i], 2), Block(ch[i], ch[i], 1))])
        self.head = nn.Linear(ch[-1], 1)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean((2, 3))).squeeze(1)


def normalize(x):
    """x: float (N, 3, R, R), A and B in [0, 1], mask 0/1. A and B standardized inside the mask, zero outside."""
    m = (x[:, 2:3] > 0.5).float()
    n = m.sum((2, 3), keepdim=True).clamp(min=1)
    ab = x[:, :2]
    mu = (ab * m).sum((2, 3), keepdim=True) / n
    sd = (((ab - mu) ** 2) * m).sum((2, 3), keepdim=True).div(n).sqrt().clamp(min=1e-3)
    return torch.cat([(ab - mu) / sd * m, m], 1)


def load(path):
    """A trained network on the CPU. weights_only: the file may hold tensors and plain values, never code."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Net(ck["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["state"])
    return model.eval()


@torch.no_grad()
def logits(models, X):
    """X: uint8 array (N, 3, R, R) of aligned pair images. Returns (len(models), N): each network's logit, the mean
    over both orders of the pair (A then B, and B then A), in float32."""
    x = torch.from_numpy(X).float() / 255
    a = normalize(x).contiguous(memory_format=torch.channels_last)
    b = normalize(x[:, [1, 0, 2]]).contiguous(memory_format=torch.channels_last)
    return torch.stack([(m(a) + m(b)) / 2 for m in models]).numpy()
