"""Synthetic dies and struck specimens with known truth, for tests and planted-fault controls.

A type fixes the design (legend letters, central strokes, bead count). Each die re-engraves that design by hand:
letters, strokes and beads move a little, and tool marks or a crack are added. Specimens strike a die onto an
irregular flan, off centre, with uneven strike, wear, toning, random light, rotation, scale and noise.
Duplicates re-photograph one specimen with new light, rotation and scale but the same flan, wear and toning.
Controls for particular failures: control-marked dies (one design, a mark per die), dies whose crack grows with
use, and ruined (unreadable) specimens.
"""
import string

import cv2
import numpy as np

S = 400  # die canvas


def _bezier(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def make_type(rng):
    letters = "".join(rng.choice(list(string.ascii_uppercase), size=int(rng.integers(10, 17))))
    strokes = []
    for _ in range(int(rng.integers(5, 10))):
        pts = rng.uniform(0.3 * S, 0.7 * S, size=(3, 2))
        strokes.append((pts, int(rng.integers(5, 11))))
    blobs = [(rng.uniform(0.35 * S, 0.65 * S, 2), rng.uniform(14, 34, 2), rng.uniform(0, 180))
             for _ in range(int(rng.integers(1, 3)))]
    return {"letters": letters, "strokes": strokes, "blobs": blobs, "beads": int(rng.integers(36, 60)),
            "font": int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]))}


def make_die(typ, rng, jitter=1.0, crack_prob=0.3):
    """Height map in [0, 1] for one hand-cut die of a type."""
    H = np.zeros((S, S), np.float32)
    c = S / 2
    n = len(typ["letters"])
    start = rng.uniform(-0.05, 0.05) * jitter + 0.6
    span = 1.55 + rng.uniform(-0.04, 0.04) * jitter
    for i, ch in enumerate(typ["letters"]):
        ang = np.pi * (start + span * i / max(1, n - 1)) + rng.normal(0, 0.012 * jitter)
        r = 0.80 * c + rng.normal(0, 2.0 * jitter)
        patch = np.zeros((48, 48), np.uint8)
        scale = 1.0 + rng.normal(0, 0.06 * jitter)
        cv2.putText(patch, ch, (10, 38), typ["font"], 1.05 * scale, 255, 3, cv2.LINE_AA)
        rot = np.degrees(ang) - 90 + rng.normal(0, 4 * jitter)
        Mr = cv2.getRotationMatrix2D((24, 24), -rot, 1.0)
        patch = cv2.warpAffine(patch, Mr, (48, 48))
        x, y = int(c + r * np.cos(ang)) - 24, int(c - r * np.sin(ang)) - 24
        if 0 <= x < S - 48 and 0 <= y < S - 48:
            H[y:y + 48, x:x + 48] = np.maximum(H[y:y + 48, x:x + 48], patch / 255.0 * 0.8)
    for pts, w in typ["strokes"]:
        p = pts + rng.normal(0, 2.5 * jitter, pts.shape)
        curve = _bezier(p[0], p[1], p[2]).astype(np.int32)
        cv2.polylines(H, [curve], False, 0.9, int(max(2, w + rng.normal(0, 1.0 * jitter))), cv2.LINE_AA)
    for (cx, cy), (ax, ay), ang in typ["blobs"]:
        cv2.ellipse(H, (int(cx + rng.normal(0, 2 * jitter)), int(cy + rng.normal(0, 2 * jitter))),
                    (int(ax * (1 + rng.normal(0, 0.05 * jitter))), int(ay * (1 + rng.normal(0, 0.05 * jitter)))),
                    ang + rng.normal(0, 4 * jitter), 0, 360, 1.0, -1, cv2.LINE_AA)
    nb = typ["beads"] + int(rng.integers(-2, 3))
    ph = rng.uniform(0, 2 * np.pi)
    for i in range(nb):
        a = ph + 2 * np.pi * i / nb
        cv2.circle(H, (int(c + 0.93 * c * np.cos(a)), int(c + 0.93 * c * np.sin(a))), 3, 0.7, -1, cv2.LINE_AA)
    for _ in range(int(rng.integers(6, 16))):  # engraver's tool marks unique to the die
        x, y = rng.uniform(0.15 * S, 0.85 * S, 2)
        if rng.random() < 0.5:
            cv2.circle(H, (int(x), int(y)), int(rng.integers(1, 3)), 0.5, -1, cv2.LINE_AA)
        else:
            d = rng.normal(0, 6, 2)
            cv2.line(H, (int(x), int(y)), (int(x + d[0]), int(y + d[1])), 0.45, 1, cv2.LINE_AA)
    if rng.random() < crack_prob:  # die crack: shows on coins as a raised line
        pts = [rng.uniform(0.1 * S, 0.9 * S, 2)]
        for _ in range(4):
            pts.append(pts[-1] + rng.normal(0, 18, 2))
        cv2.polylines(H, [np.array(pts, np.int32)], False, 0.55, 1, cv2.LINE_AA)
    return cv2.GaussianBlur(H, (0, 0), 1.1)


def control_marked_dies(typ, rng, marks):
    """Dies of a control-marked issue: one design copied exactly, each die adding its own mark (a numeral or
    letters) at the same place below the centre. Same-die and other-die pairs then differ only in the mark."""
    base = np.zeros((S, S), np.float32)
    c = S / 2
    n = len(typ["letters"])
    for i, ch in enumerate(typ["letters"]):
        ang = np.pi * (0.6 + 1.55 * i / max(1, n - 1))
        patch = np.zeros((48, 48), np.uint8)
        cv2.putText(patch, ch, (10, 38), typ["font"], 1.05, 255, 3, cv2.LINE_AA)
        patch = cv2.warpAffine(patch, cv2.getRotationMatrix2D((24, 24), -(np.degrees(ang) - 90), 1.0), (48, 48))
        x, y = int(c + 0.8 * c * np.cos(ang)) - 24, int(c - 0.8 * c * np.sin(ang)) - 24
        if 0 <= x < S - 48 and 0 <= y < S - 48:
            base[y:y + 48, x:x + 48] = np.maximum(base[y:y + 48, x:x + 48], patch / 255.0 * 0.8)
    for pts, w in typ["strokes"]:
        cv2.polylines(base, [_bezier(pts[0], pts[1], pts[2]).astype(np.int32)], False, 0.9, int(w), cv2.LINE_AA)
    for (cx, cy), (ax, ay), ang in typ["blobs"]:
        cv2.ellipse(base, (int(cx), int(cy)), (int(ax), int(ay)), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
    for i in range(typ["beads"]):
        a = 2 * np.pi * i / typ["beads"]
        cv2.circle(base, (int(c + 0.93 * c * np.cos(a)), int(c + 0.93 * c * np.sin(a))), 3, 0.7, -1, cv2.LINE_AA)
    dies = []
    for mk in marks:
        mark = np.zeros((S, S), np.uint8)  # OpenCV draws text on 8-bit images only
        cv2.putText(mark, mk, (int(c - 14 * len(mk)), int(0.72 * S)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3,
                    cv2.LINE_AA)
        dies.append(cv2.GaussianBlur(np.maximum(base, mark / 255.0 * 0.85).astype(np.float32), (0, 0), 1.1))
    return dies


def damage(rng, segments=10):
    """A die crack that grows with use, and a die break (a lump) that appears late. Returns a plan for add_damage."""
    pts = [rng.uniform(0.25 * S, 0.75 * S, 2)]
    heading = rng.uniform(0, 2 * np.pi)
    for _ in range(segments):
        heading += rng.normal(0, 0.35)
        pts.append(pts[-1] + 16 * np.array([np.cos(heading), np.sin(heading)]))
    return {"crack": np.array(pts), "lump": rng.uniform(0.3 * S, 0.7 * S, 2), "lump_at": rng.uniform(0.45, 0.8)}


def add_damage(die, plan, t):
    """Die at stage t in [0, 1] of its life: the crack has run a fraction t of its course, the lump shows after
    plan['lump_at']."""
    H = die.copy()
    pts = plan["crack"]
    n = max(1, int(round(t * (len(pts) - 1))))
    if t > 0:
        cv2.polylines(H, [pts[:n + 1].astype(np.int32)], False, 0.6, 2, cv2.LINE_AA)
    if t >= plan["lump_at"]:
        x, y = plan["lump"].astype(int)
        cv2.circle(H, (int(x), int(y)), 6, 0.75, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(H, (0, 0), 0.6)


def ruin(img, rng):
    """An unreadable specimen as archives hold them: a corroded coin or a smudged copy, with the design lost under
    blur, low contrast and blotchy noise."""
    f = img.astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(4.0, 7.0))
    blot = cv2.GaussianBlur(rng.normal(0, 1, f.shape).astype(np.float32), (0, 0), rng.uniform(2.0, 4.0))
    f = f.mean() + 0.35 * (f - f.mean()) + 60 * blot / (np.abs(blot).max() + 1e-6)
    f += rng.normal(0, 12, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def strike(die, rng, wear=None, offset=None):
    """Physical specimen: struck relief on an irregular flan, before photography."""
    wear = rng.uniform(0.0, 0.7) if wear is None else wear
    off = rng.normal(0, 0.05 * S, 2) if offset is None else offset
    M = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
    H = cv2.warpAffine(die, M, (S, S))
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    g = rng.normal(0, 1, 2)
    strength = np.clip(1.0 - 0.35 * rng.random() * ((xx - S / 2) * g[0] + (yy - S / 2) * g[1]) / S, 0.5, 1.0)
    H = H * strength
    if wear > 0:
        H = cv2.GaussianBlur(H, (0, 0), 0.6 + 2.2 * wear)
        q = np.quantile(H, 0.9)
        H = H - 0.6 * wear * np.maximum(H - 0.5 * q, 0)
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rad = 0.47 * S * (1 + 0.03 * np.cumsum(rng.normal(0, 0.25, 72)) / 6) * rng.uniform(0.93, 1.03)
    rad = cv2.GaussianBlur(rad.reshape(1, -1).astype(np.float32), (0, 0), 3).ravel()
    poly = np.stack([S / 2 + rad * np.cos(ang), S / 2 + rad * np.sin(ang)], 1).astype(np.int32)
    flan = np.zeros((S, S), np.uint8)
    cv2.fillPoly(flan, [poly], 255)
    tone = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 25)
    tone = 0.85 + 0.15 * tone / (np.abs(tone).max() + 1e-6)
    return {"H": H.astype(np.float32), "flan": flan, "tone": tone.astype(np.float32)}


def photograph(spec, rng, out_size=None, dark_bg=None, realistic=True):
    """Render a specimen as a grayscale photo.

    realistic=True follows numismatic photography: light from the upper left (azimuth 135 +- 25 degrees in the
    camera frame) and the coin set roughly upright (rotation +- 15 degrees). realistic=False lights and rotates at
    random, a stress test well beyond real archives."""
    H, flan, tone = spec["H"], spec["flan"], spec["tone"]
    rot = rng.normal(0, 15) if realistic else rng.uniform(0, 360)
    # light is fixed in the camera frame, so rotating the coin moves the light relative to the design
    az_cam = np.radians(rng.normal(135, 25)) if realistic else rng.uniform(0, 2 * np.pi)
    az = az_cam - np.radians(rot)
    el = rng.uniform(np.radians(30), np.radians(65))
    gy, gx = np.gradient(H * 18.0)
    L = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    nz = 1.0 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    shade = np.clip((-gx * nz) * L[0] + (-gy * nz) * L[1] + nz * L[2], 0, 1)
    img = tone * (0.25 + 0.75 * shade) * 200
    dark = rng.random() < 0.5 if dark_bg is None else dark_bg
    bg = 25.0 if dark else 225.0
    img = np.where(flan > 0, img, bg).astype(np.float32)
    Mr = cv2.getRotationMatrix2D((S / 2, S / 2), rot, 1.0)
    img = cv2.warpAffine(img, Mr, (S, S), borderValue=bg)
    out = int(rng.integers(300, 700)) if out_size is None else out_size
    pad = int(S * rng.uniform(0.08, 0.25))
    canvas = np.full((S + 2 * pad, S + 2 * pad), bg, np.float32)
    canvas[pad:pad + S, pad:pad + S] = img
    canvas = cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)
    canvas += rng.normal(0, rng.uniform(1, 5), canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def make_study(n_types=3, dies_per_type=(4, 10), coins_per_die_mean=3.0, dup_rate=0.1, seed=0, realistic=True):
    """Returns list of dicts: image, type, die, specimen, duplicate_of (specimen id or None)."""
    rng = np.random.default_rng(seed)
    out = []
    sid = 0
    for t in range(n_types):
        typ = make_type(rng)
        for d in range(int(rng.integers(*dies_per_type))):
            die = make_die(typ, rng)
            for _ in range(max(1, int(rng.geometric(1.0 / coins_per_die_mean)))):
                spec = strike(die, rng)
                out.append({"image": photograph(spec, rng, realistic=realistic), "type": "T%d" % t,
                            "die": "T%d-D%d" % (t, d), "specimen": "S%d" % sid, "duplicate_of": None})
                if rng.random() < dup_rate:
                    out.append({"image": photograph(spec, rng, realistic=realistic), "type": "T%d" % t,
                                "die": "T%d-D%d" % (t, d), "specimen": "S%d" % sid, "duplicate_of": "S%d" % sid})
                sid += 1
    return out
