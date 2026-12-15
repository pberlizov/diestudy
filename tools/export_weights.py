"""Export research checkpoints as the release's weight files: tensors and the few numbers the loaders read, nothing
else (no training arguments, no paths), every tensor bit-identical to the source.

    python tools/export_weights.py embed SRC.pt OUT.pt
    python tools/export_weights.py net SRC.pt OUT.pt

embed: {"state", "res"} (diestudy.embed.load); net: {"state", "width"} (diestudy.verify_net.load). The tool reloads
the written file, requires torch.equal on every tensor and the same keys, refuses a file whose bytes contain a path
from the research machines, then runs the network on fixed random inputs from both files and requires identical
outputs. Prints one JSON line: file, bytes, sha256, and the source's sha256 and kept values.
A planted control (--plant) changes one weight by one unit in the last place; the comparison must then fail.
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEEP = {"embed": ("res",), "net": ("width",)}
PATH_MARKERS = (b"/mnt/", b"/data/", b"/home/", b"/Users/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _outputs(kind, ck):
    """The network's output on fixed random inputs, built from checkpoint dict ck."""
    import torch
    torch.manual_seed(20261215)
    if kind == "net":
        from diestudy import verify_net
        m = verify_net.Net(ck["width"]).to(memory_format=torch.channels_last)
        m.load_state_dict(ck["state"])
        X = np.random.default_rng(0).integers(0, 256, (8, 3, verify_net_res(), verify_net_res()), dtype=np.uint8)
        return verify_net.logits([m.eval()], X)
    from diestudy import embed
    m = embed._model_class()(res=int(ck["res"]))
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m.eval()
    r = int(ck["res"])
    x = torch.rand(2, r, r)
    msk = (torch.rand(2, r, r) > 0.2).float()
    with torch.no_grad():
        return m(x, msk).numpy()


def verify_net_res():
    from diestudy.verify import R
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=sorted(KEEP))
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--plant", action="store_true", help="control: corrupt one weight; the check must fail")
    ap.add_argument("--plant-path", action="store_true", help="control: keep a research path; the check must fail")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    src = torch.load(a.src, map_location="cpu", weights_only=True)
    state = {k: v.detach().clone().contiguous() for k, v in src["state"].items()}
    if a.plant:
        k = next(k for k, v in state.items() if v.is_floating_point() and v.numel() > 1)
        flat = state[k].view(-1)
        flat[0] = torch.nextafter(flat[0], flat[0] + 1)
    out = {"state": state}
    for key in KEEP[a.kind]:
        out[key] = int(src[key])
    torch.save(dict(out, args={"data": "/mnt/planted/path"}) if a.plant_path else out, a.out)

    back = torch.load(a.out, map_location="cpu", weights_only=True)
    problems = []
    if set(back) != {"state", *KEEP[a.kind]}:
        problems.append("keys %s" % sorted(back))
    if set(back["state"]) != set(src["state"]):
        problems.append("state keys differ")
    else:
        bad = [k for k in src["state"] if not (back["state"][k].dtype == src["state"][k].dtype
                                               and torch.equal(back["state"][k], src["state"][k]))]
        if bad:
            problems.append("%d tensors differ (first %s)" % (len(bad), bad[0]))
    with zipfile.ZipFile(a.out) as z:
        for name in z.namelist():
            inner = name.split("/", 1)[-1]
            if inner.startswith("data/") and inner[5:].isdigit():  # a tensor's raw storage, named by torch
                continue
            data = z.read(name)
            hit = [m.decode() for m in PATH_MARKERS if m in data or m in inner.encode()]
            if hit:
                problems.append("%s holds %s" % (name, hit))
    same = np.array_equal(_outputs(a.kind, src), _outputs(a.kind, back))
    if not same:
        problems.append("outputs differ")
    rep = {"file": os.path.basename(a.out), "bytes": os.path.getsize(a.out), "sha256": sha256(a.out),
           "source_sha256": sha256(a.src), "kept": {k: out[k] for k in KEEP[a.kind]},
           "tensors": len(state), "dtypes": sorted({str(v.dtype) for v in state.values()}),
           "dropped": sorted(set(src) - set(out)), "outputs_identical": bool(same), "problems": problems}
    print(json.dumps(rep))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
