"""Unreadable specimens. A corroded coin or a smudged copy matches nothing, so clustering makes it a die of its own
and inflates the die count; a numismatist leaves such specimens out of a die count. This module scores each image's
readability with measures of the image alone. Its match scores are never used: they cannot tell an unreadable coin
from a coin whose die appears only once.

Training labels come from studies with known dies: an image whose die appears on other coins of the study is
readable if some true link to it scores well and unreadable if every true link scores poorly.
"""
import math

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import match

MEASURES = ["log_sharpness", "contrast", "hp_std", "noise_ratio", "log_features", "grad_mean", "log_radius"]


def measures(P, n_features):
    """Image measures inside the coin (rim excluded): detail energy, gradient strength, the share of very fine
    noise in the detail, keypoint count, sharpness, contrast and source resolution."""
    img = P.image.astype(np.float32)
    m = match.inner_disc(P.mask) > 0
    hp = match.highpass(img, 6.0)[m]
    vh = (cv2.GaussianBlur(img, (0, 0), 0.7) - cv2.GaussianBlur(img, (0, 0), 1.6))[m]
    g = cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))[m]
    q = P.quality or {}
    return {"log_sharpness": math.log1p(float(q.get("sharpness", 0.0))), "contrast": float(q.get("contrast", 0.0)),
            "hp_std": float(hp.std()), "noise_ratio": float(vh.std() / (hp.std() + 1e-6)),
            "log_features": math.log1p(n_features), "grad_mean": float(g.mean()),
            "log_radius": math.log1p(float(q.get("radius_px", 0.0)))}


def table(keys, cache_dir):
    from . import batch
    rows = []
    for k in keys:
        P, f = batch.load(cache_dir, k)
        rows.append(dict(measures(P, len(f[1])), key=k))
    return pd.DataFrame(rows).set_index("key")


def labels(pairs, p_col="p", hi=0.5, lo=0.1):
    """1 unreadable: the image has die-mates and every true link to it scores under lo; 0 readable: some true link
    scores hi or more. Images without die-mates, or in between, are unlabelled (NaN)."""
    t = pairs[pairs.same_die.astype(bool)]
    best = pd.concat([t[["key_a", p_col]].set_axis(["key", "p"], axis=1),
                      t[["key_b", p_col]].set_axis(["key", "p"], axis=1)]).groupby("key").p.max()
    lab = pd.Series(np.nan, index=best.index)
    lab[best < lo] = 1.0
    lab[best >= hi] = 0.0
    return lab


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


class ReadabilityModel:
    def __init__(self):
        self.model = _model()

    def fit(self, X, y):
        self.model.fit(X[MEASURES].values, np.asarray(y, int))
        return self

    def predict(self, X):
        """Probability that each image is unreadable."""
        return self.model.predict_proba(X[MEASURES].values)[:, 1]

    def save(self, path):
        joblib.dump({"model": self.model, "measures": MEASURES}, path)

    @classmethod
    def load(cls, path):
        m = cls()
        m.model = joblib.load(path)["model"]
        return m


def held_out(X, lab, group, n_splits=5):
    """Probability of being unreadable for every image, each from a model fitted on labelled images of other
    groups only (folds keep whole groups together)."""
    keys = X.index
    g = np.asarray(group.loc[keys])
    out = pd.Series(np.nan, index=keys)
    k = min(n_splits, len(set(g)))
    for tr, te in GroupKFold(n_splits=k).split(X, groups=g):
        ltr = lab.reindex(keys[tr]).dropna()
        if ltr.nunique() < 2:
            continue
        m = ReadabilityModel().fit(X.loc[ltr.index], ltr.values)
        out.iloc[te] = m.predict(X.iloc[te])
    return out
