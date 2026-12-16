"""Coin localisation, cropping, photometric normalisation and image-quality flags.

Every image goes through the same steps so pair scores compare like with like:
find the coin disc, crop a square around it at a fixed size, flatten the background,
denoise lightly and equalise contrast locally (CLAHE). The coin silhouette is kept,
because the flan outline separates two photographs of one coin from two coins of one die.
"""
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

SIZE = 512


@dataclass
class Prepared:
    image: np.ndarray            # SIZE x SIZE uint8, normalised
    mask: np.ndarray             # SIZE x SIZE uint8, analysis disc (255 inside)
    silhouette: np.ndarray       # SIZE x SIZE uint8, actual flan outline (255 inside)
    circle: tuple                # (cx, cy, r) in source pixels
    method: str                  # how the coin was found
    quality: dict = field(default_factory=dict)


def load_gray(path):
    """Grayscale image of any path: the bytes are read by Python and decoded by OpenCV, because cv2.imread cannot
    open paths with non-ASCII characters on Windows (a folder named 'Münzkabinett' would fail)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as e:
        raise ValueError("unreadable image: %s (%s)" % (path, e)) from e
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if img is None:
        raise ValueError("unreadable image: %s" % path)
    return img


def save_image(path, img, params=()):
    """cv2.imwrite for any path (see load_gray): encode by the file's extension, write the bytes with Python."""
    ext = os.path.splitext(str(path))[1] or ".png"
    ok, buf = cv2.imencode(ext, img, list(params))
    if not ok:
        raise ValueError("could not encode %s" % path)
    buf.tofile(str(path))


def _largest_component(binary):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n <= 1:
        return None, 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == i).astype(np.uint8) * 255, int(stats[i, cv2.CC_STAT_AREA])


def locate_coin(gray):
    """Return (cx, cy, r, method, silhouette) in source pixels.

    Otsu threshold on a blurred copy, taking whichever side differs from the image border as the coin;
    the largest component gives the silhouette and its circle. Falls back to a Hough circle, then to the
    image centre, and says which one it used.
    """
    h, w = gray.shape
    scale = min(1.0, 600.0 / max(h, w))
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    b = cv2.GaussianBlur(g, (0, 0), 2.5)
    border = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]]).astype(np.float32)
    t, th = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.median(border) > t:
        th = 255 - th
    k = max(3, int(round(min(g.shape) / 80)) | 1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    comp, area = _largest_component(th)
    if comp is not None and 0.08 * g.size < area < 0.97 * g.size:
        # fill holes so dark details inside the coin do not punch through the silhouette
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c0 = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, [c0], -1, 255, -1)
        area = int((filled > 0).sum())
        perim = cv2.arcLength(c0, True)
        circularity = 4 * np.pi * area / (perim * perim + 1e-6)
        (cx, cy), r_enc = cv2.minEnclosingCircle(c0)
        r_eq = np.sqrt(area / np.pi)
        if circularity < 0.55 or r_enc > 1.35 * r_eq:
            # the component is not coin-shaped (handwriting or a neighbouring coin touches it): peel it with an
            # opening as large as a tenth of the coin, then keep the largest round part
            k2 = max(5, int(0.2 * r_eq) | 1)
            peeled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
            comp2, area2 = _largest_component(peeled)
            if comp2 is not None and area2 > 0.3 * area:
                cnts2, _ = cv2.findContours(comp2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c0 = max(cnts2, key=cv2.contourArea)
                filled = np.zeros_like(comp)
                cv2.drawContours(filled, [c0], -1, 255, -1)
                area = int((filled > 0).sum())
                (cx, cy), r_enc = cv2.minEnclosingCircle(c0)
                r_eq = np.sqrt(area / np.pi)
                method = "otsu_peeled"
            else:
                method = "otsu_irregular"
        else:
            method = "otsu"
        r = r_eq if r_enc > 1.25 * r_eq else 0.5 * (r_enc + r_eq)
        sil = cv2.resize(filled, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 1 else filled
        return cx / scale, cy / scale, r / scale, method, sil
    circles = cv2.HoughCircles(b, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(g.shape),
                               param1=80, param2=35, minRadius=int(0.2 * min(g.shape)),
                               maxRadius=int(0.6 * min(g.shape)))
    if circles is not None:
        cx, cy, r = [float(v) for v in circles[0, 0]]
        sil = np.zeros((h, w), np.uint8)
        cv2.circle(sil, (int(cx / scale), int(cy / scale)), int(r / scale), 255, -1)
        return cx / scale, cy / scale, r / scale, "hough", sil
    sil = np.zeros((h, w), np.uint8)
    cv2.circle(sil, (w // 2, h // 2), int(0.48 * min(h, w)), 255, -1)
    return w / 2.0, h / 2.0, 0.48 * min(h, w), "centre", sil


def crop_matrix(cx, cy, r, size=SIZE, pad=1.06):
    s = size / (2.0 * r * pad)
    return np.array([[s, 0, size / 2.0 - s * cx], [0, s, size / 2.0 - s * cy]], np.float32)


def quality_flags(norm, mask, r_src, method):
    inside = mask > 0
    lap = cv2.Laplacian(norm, cv2.CV_32F)
    q = {
        "radius_px": float(r_src),
        "sharpness": float(lap[inside].var()),
        "contrast": float(norm[inside].std()),
        "saturated": float(((norm[inside] <= 2) | (norm[inside] >= 253)).mean()),
        "locator": method,
    }
    flags = []
    if r_src < 90:
        flags.append("low_resolution")
    if q["sharpness"] < 40:
        flags.append("blurry")
    if q["contrast"] < 12:
        flags.append("low_contrast")
    if q["saturated"] > 0.15:
        flags.append("clipped")
    if method in ("centre", "otsu_irregular"):
        flags.append("coin_not_found" if method == "centre" else "coin_outline_irregular")
    q["flags"] = flags
    return q


PROFILES = {
    # museum or sale photograph: find the coin, light denoising
    "photo": {"crop": "auto", "descreen": 0.0},
    # scanned catalogue plate or photocopy cut out around the coin by hand: the crop is the coin, and halftone
    # dots are blurred away before anything is compared
    "print": {"crop": "fill", "descreen": 1.3},
}


def prepare(gray, size=SIZE, denoise=True, clahe_clip=2.0, pad=1.06, profile="photo"):
    opts = PROFILES.get(profile, PROFILES["photo"])
    if opts["crop"] == "fill":
        h, w = gray.shape
        cx, cy, r, method = w / 2.0, h / 2.0, 0.49 * min(h, w), "fill"
        sil = np.zeros((h, w), np.uint8)
        cv2.circle(sil, (int(cx), int(cy)), int(r), 255, -1)
    else:
        cx, cy, r, method, sil = locate_coin(gray)
    if opts["descreen"] > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), opts["descreen"] * max(1.0, min(gray.shape) / size))
    M = crop_matrix(cx, cy, r, size, pad)
    interp = cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC
    crop = cv2.warpAffine(gray, M, (size, size), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    sil_n = cv2.warpAffine(sil, M, (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size / (2 * pad) * 0.97), 255, -1)
    if denoise:
        crop = cv2.fastNlMeansDenoising(crop, None, h=4, templateWindowSize=7, searchWindowSize=21)
    norm = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(crop)
    fill = int(np.median(norm[mask > 0]))
    norm = norm.copy()
    norm[mask == 0] = fill
    q = quality_flags(norm, mask, r, method)
    return Prepared(norm, mask, sil_n, (float(cx), float(cy), float(r)), method, q)


def split_sides(gray):
    """Split a photo holding obverse and reverse side by side (or stacked) into two images, else None."""
    h, w = gray.shape
    if w > 1.6 * h:
        return gray[:, : w // 2], gray[:, w // 2:]
    if h > 1.6 * w:
        return gray[: h // 2], gray[h // 2:]
    return None
