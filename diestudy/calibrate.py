"""Calibrated die-link probabilities for pair features.

A logistic model on a few stable features, then isotonic recalibration of out-of-fold scores, with folds that keep
whole groups (types, hoards or sets) together so no group is scored by a model that saw it. The probabilities fit()
returns are nested: the isotonic map applied to a held-out fold is fitted on the other folds only, so no group's
probabilities depend on its own labels.
"""
import inspect
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = ["log_inliers", "inlier_ratio", "ssim_dist", "cs_mean", "ncc", "hp_ncc", "search_corr",
           "log_g_inliers", "g_ratio", "patch_agree"]


# local disagreement (control marks and other small die differences) and XFeat correspondences
LOCAL = ["loc_min", "loc_neg", "loc_blob"]
XFEAT = ["xf_log_inliers", "xf_ratio", "xf_hp_ncc"]
NET = ["logit", "hmax"]  # the aligned-pair network (diestudy.verify)

_DERIVED = {"log_inliers": "n_inliers", "log_g_inliers": "g_inliers", "xf_log_inliers": "xf_inliers"}
FORMAT = "diestudy-link-model/1"


def design(df, columns=None):
    """Feature matrix for the link model. Every feature is defined for every pair, so a missing value is a bug."""
    cols = []
    for c in columns or COLUMNS:
        v = np.log1p(df[_DERIVED[c]].astype(float)) if c in _DERIVED else df[c].astype(float)
        cols.append(np.asarray(v, float))
    X = np.column_stack(cols)
    if np.isnan(X).any():
        bad = [c for c, v in zip(columns or COLUMNS, X.T) if np.isnan(v).any()]
        raise ValueError("link-model features with missing values: %s" % ", ".join(bad))
    return X


def logistic(C=1.0, **kw):
    """Logistic regression with inverse penalty C. scikit-learn 1.10 names the penalty alpha = 1 / C and 1.14 drops C,
    so the penalty goes under whichever name the installed version takes."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, **kw)
    return LogisticRegression(C=C, **kw)


def _base():
    return make_pipeline(StandardScaler(), logistic(0.5, class_weight="balanced", max_iter=5000))


def _iso():
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)


def _oof_scores(X, y, groups, k):
    """Grouped out-of-fold decision scores; a fold whose training rows hold one class gets 0."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if y[tr].min() == y[tr].max():
            continue
        oof[te] = _base().fit(X[tr], y[tr]).decision_function(X[te])
    return oof


class LinkModel:
    def __init__(self, columns=None):
        self.columns = list(columns or COLUMNS)
        self.model = _base()
        self.iso = None
        self._lin = None  # the model as plain numbers, when loaded from JSON (then model and iso are None)
        self.base_rate = None
        self.report = {}
        self.setting = None  # recommended clustering: {"linkage": ..., "threshold": ...}, chosen where it was fitted

    def X(self, df):
        return design(df, self.columns)

    def fit(self, df, y, groups, n_splits=5):
        """Fits on all rows and returns nested out-of-fold probabilities: for each held-out fold the logistic
        model and the isotonic map are both fitted on the other folds only. The saved isotonic map, for new
        studies, is fitted on every row's out-of-fold score."""
        X, y, groups = self.X(df), np.asarray(y, int), np.asarray(groups)
        k = min(n_splits, len(set(groups)))
        p = 1 / (1 + np.exp(-np.zeros(len(y))))
        if k >= 2:
            oof = _oof_scores(X, y, groups, k)
            self.iso = _iso().fit(oof, y)
            p = np.full(len(y), float(y.mean()))
            for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
                if y[tr].min() == y[tr].max():
                    continue
                score = _base().fit(X[tr], y[tr]).decision_function(X[te])
                kin = min(k, len(set(groups[tr])))
                if kin < 2:
                    p[te] = 1 / (1 + np.exp(-score))
                    continue
                inner = _oof_scores(X[tr], y[tr], groups[tr], kin)
                p[te] = _iso().fit(inner, y[tr]).predict(score)
        self.model.fit(X, y)
        self.base_rate = float(y.mean())
        self.report = {"rows": int(len(y)), "links": int(y.sum()), "groups": int(len(set(groups))), "folds": int(k),
                       "brier_oof": float(np.mean((p - y) ** 2)), "columns": self.columns}
        return p

    def _arrays(self):
        """The fitted model as plain numbers: scaler, logistic weights and the isotonic map's knots."""
        if self.model is None:
            return self._lin
        sc, lr = self.model.named_steps["standardscaler"], self.model.named_steps["logisticregression"]
        d = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_.ravel().tolist(),
             "intercept": float(lr.intercept_.ravel()[0])}
        if self.iso is not None:
            d["iso_x"], d["iso_y"] = self.iso.X_thresholds_.tolist(), self.iso.y_thresholds_.tolist()
        return d

    def score(self, df):
        """The logistic model's decision score (log-odds before the isotonic map) for each pair."""
        if self.model is not None:
            return self.model.decision_function(self.X(df))
        a = self._lin
        return ((self.X(df) - np.asarray(a["mean"])) / np.asarray(a["scale"])) @ np.asarray(a["coef"]) + a["intercept"]

    def predict(self, df):
        s = self.score(df)
        if self.model is None:
            a = self._lin
            return np.interp(s, a["iso_x"], a["iso_y"]) if "iso_x" in a else 1 / (1 + np.exp(-s))
        return self.iso.predict(s) if self.iso is not None else 1 / (1 + np.exp(-s))

    def to_dict(self):
        return {"format": FORMAT, "columns": self.columns, "base_rate": self.base_rate, "setting": self.setting,
                "report": self.report, **self._arrays()}

    def save(self, path):
        """Writes JSON (plain numbers, no pickle) when the path ends in .json, else a joblib file as before."""
        if str(path).endswith(".json"):
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, indent=1)
            return
        joblib.dump({"model": self.model, "iso": self.iso, "report": self.report, "columns": self.columns,
                     "base_rate": self.base_rate, "setting": self.setting}, path)

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != FORMAT:
            raise ValueError("not a diestudy link model (format %r, expected %r)" % (d.get("format"), FORMAT))
        m = cls(d["columns"])
        m.model, m.iso = None, None
        m._lin = {k: d[k] for k in ("mean", "scale", "coef", "intercept", "iso_x", "iso_y") if k in d}
        if not len(m._lin["coef"]) == len(m._lin["mean"]) == len(m._lin["scale"]) == len(m.columns):
            raise ValueError("link model: %d columns but %d weights" % (len(m.columns), len(m._lin["coef"])))
        m.report, m.base_rate, m.setting = d.get("report", {}), d.get("base_rate"), d.get("setting")
        return m

    @classmethod
    def load(cls, path):
        """A .json model is plain numbers and safe to load from anywhere. Any other file is read with joblib, which
        uses pickle: load only files you trust (your own, from an earlier version of diestudy)."""
        if str(path).endswith(".json"):
            with open(path) as f:
                return cls.from_dict(json.load(f))
        d = joblib.load(path)
        m = cls(d.get("columns"))
        m.model, m.iso, m.report, m.base_rate = d["model"], d["iso"], d["report"], d.get("base_rate")
        m.setting = d.get("setting")
        return m

    def needs_xfeat(self):
        return any(c in XFEAT for c in self.columns)

    def needs_net(self):
        return any(c in NET for c in self.columns)


def reliability(p, y, bins=10):
    """Observed link rate per predicted-probability bin, for a calibration plot or table."""
    p, y = np.asarray(p), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            rows.append({"bin": "%.1f-%.1f" % (lo, hi), "n": int(m.sum()), "mean_p": float(p[m].mean()),
                         "observed": float(y[m].mean())})
    return pd.DataFrame(rows)
