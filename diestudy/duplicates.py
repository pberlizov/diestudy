"""Same-specimen detection: two photographs of one physical coin (often one coin resold) must count once.

After the pair is aligned on the design, two photos of one coin also agree on the flan outline and on the wear,
while two coins of one die differ there. The model scores that; it only looks at pairs already likely to share
a die. Flags go to review; nothing is merged without a decision.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = ["sil_iou", "hp_ncc", "ncc", "ssim_dist", "log_inliers", "lf_ncc", "vhf_ncc", "log_g_inliers"]


def design(df):
    return pd.DataFrame({
        "sil_iou": df["sil_iou"].astype(float), "hp_ncc": df["hp_ncc"].astype(float), "ncc": df["ncc"].astype(float),
        "ssim_dist": df["ssim_dist"].astype(float), "log_inliers": np.log1p(df["n_inliers"].astype(float)),
        "lf_ncc": df["lf_ncc"].astype(float), "vhf_ncc": df["vhf_ncc"].astype(float),
        "log_g_inliers": np.log1p(df["g_inliers"].astype(float)),
    })[COLUMNS].values


class DuplicateModel:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000))

    def fit(self, df, is_duplicate):
        """Fit on same-die pairs only: duplicates against distinct coins of one die."""
        self.model.fit(design(df), np.asarray(is_duplicate, int))
        return self

    def predict(self, df):
        return self.model.predict_proba(design(df))[:, 1]

    def save(self, path):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        m = cls()
        m.model = joblib.load(path)
        return m


def flag(df, p_link, model, link_min=0.5, dup_min=0.5):
    """Rows of df (pairs) that look like the same coin. Returns a DataFrame sorted by duplicate score."""
    m = np.asarray(p_link) >= link_min
    out = df.loc[m].copy()
    if len(out) == 0:
        out["p_duplicate"] = []
        return out
    out["p_duplicate"] = model.predict(out)
    return out[out.p_duplicate >= dup_min].sort_values("p_duplicate", ascending=False)
