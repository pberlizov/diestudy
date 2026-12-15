"""Both sides together. Two coins that share a reverse die usually share an obverse die too, because dies were used
in pairs at the mint: in the RRDP, 75% of coin pairs on one reverse die also share the obverse die, against 1.2% of
coin pairs of an issue. The link model scores each side alone; this module combines a coin pair's two probabilities
through the joint prior of (same obverse die, same reverse die), estimated for each study by EM without labels.

The link model's probabilities are calibrated at the link rate of its training pairs. They are turned into
likelihood ratios against that rate, so the study's own prior takes over. The two sides' images are treated as
independent given the two die relations.
"""
import numpy as np
import pandas as pd

# states (same obverse, same reverse): (0,0), (0,1), (1,0), (1,1)


def likelihood_ratio(p, base):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return (p / (1 - p)) / (base / (1 - base))


def _lik(lr_obv, lr_rev):
    return np.stack([np.ones_like(lr_obv), lr_rev, lr_obv, lr_obv * lr_rev], 1)


def fit_prior(lr_obv, lr_rev, iters=1000, tol=1e-10, toward=None, weight=0.0):
    """EM estimate of the four-state prior. toward/weight shrink it toward another prior with weight pseudo-pairs."""
    L = _lik(lr_obv, lr_rev)
    pi = np.array([0.97, 0.01, 0.01, 0.01]) if toward is None else np.asarray(toward, float)
    for _ in range(iters):
        w = L * pi
        w /= w.sum(1, keepdims=True)
        new = w.sum(0) + (weight * np.asarray(toward) if toward is not None else 0.0)
        new /= new.sum()
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    return pi


def posterior(lr_obv, lr_rev, pi):
    """Probabilities of a shared obverse die and a shared reverse die given both sides' evidence."""
    w = _lik(lr_obv, lr_rev) * pi
    w /= w.sum(1, keepdims=True)
    return w[:, 2] + w[:, 3], w[:, 1] + w[:, 3]


def pairing(pi):
    """P(same obverse | same reverse) and P(same reverse | same obverse) under a prior."""
    return float(pi[3] / (pi[1] + pi[3])), float(pi[3] / (pi[2] + pi[3]))


def coin_pair(df):
    a, b = df.coin_a.astype(str).values, df.coin_b.astype(str).values
    return pd.Series([(x, y) if x < y else (y, x) for x, y in zip(a, b)], index=df.index)


def combine(pairs, base, p_col="p", group_col="issue", weight=200.0):
    """pairs: one row per coin pair and side, with coin_a, coin_b, side ('obv'/'rev'), group_col and p_col.
    Returns (a copy with q = the joint posterior for the row's side, or p_col when the coin pair lacks the other
    side; priors per group with the pooled prior under the key None). Each group's prior is shrunk toward the
    pooled one with `weight` pseudo-pairs."""
    d = pairs.copy()
    d["cp"] = coin_pair(d)
    o = d[d.side == "obv"].drop_duplicates("cp").set_index("cp")
    r = d[d.side == "rev"].drop_duplicates("cp").set_index("cp")
    both = o.index.intersection(r.index)
    J = pd.DataFrame({"group": o.loc[both, group_col].values, "p_obv": o.loc[both, p_col].values,
                      "p_rev": r.loc[both, p_col].values}, index=both)
    J["lo"], J["lr"] = likelihood_ratio(J.p_obv, base), likelihood_ratio(J.p_rev, base)
    priors = {None: fit_prior(J.lo.values, J.lr.values)}
    J["q_obv"], J["q_rev"] = np.nan, np.nan
    for g, s in J.groupby("group"):
        pi = fit_prior(s.lo.values, s.lr.values, toward=priors[None], weight=weight)
        priors[g] = pi
        qo, qr = posterior(s.lo.values, s.lr.values, pi)
        J.loc[s.index, "q_obv"], J.loc[s.index, "q_rev"] = qo, qr
    d["q"] = d[p_col].astype(float)
    for side, col in (("obv", "q_obv"), ("rev", "q_rev")):
        m = (d.side == side) & d.cp.isin(both)
        d.loc[m, "q"] = J.loc[d.loc[m, "cp"], col].values
    return d.drop(columns="cp"), priors


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _design(J):
    lo, lr = _logit(J.p_obv.values), _logit(J.p_rev.values)
    return np.column_stack([lo, lr, lo * lr])


def _logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def table(pairs, p_col="p", group_col="issue", label_col=None):
    """One row per coin pair with both sides scored: group, p_obv, p_rev (and y_obv, y_rev with labels)."""
    d = pairs.copy()
    d["cp"] = coin_pair(d)
    o = d[d.side == "obv"].drop_duplicates("cp").set_index("cp")
    r = d[d.side == "rev"].drop_duplicates("cp").set_index("cp")
    both = o.index.intersection(r.index)
    J = pd.DataFrame({"group": o.loc[both, group_col].values, "p_obv": o.loc[both, p_col].values.astype(float),
                      "p_rev": r.loc[both, p_col].values.astype(float)}, index=both)
    if label_col:
        J["y_obv"] = o.loc[both, label_col].values.astype(int)
        J["y_rev"] = r.loc[both, label_col].values.astype(int)
    return J


class JointModel:
    """Both sides combined by a fitted model: for each side, a logistic model on the two sides' logits and their
    product, learned on studies with known dies. It learns how often dies were paired and how far the two sides'
    scores share their photograph's quality, which the label-free prior cannot."""

    def __init__(self):
        self.models = {}

    def fit(self, J, n_splits=5):
        """Fits on all rows; returns held-out probabilities (folds keep whole groups together)."""
        from sklearn.model_selection import GroupKFold
        X, g = _design(J), J.group.values
        out = []
        for side in ("obv", "rev"):
            y = J["y_" + side].values
            oof = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=min(n_splits, len(set(g)))).split(X, y, g):
                oof[te] = _logistic().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            self.models[side] = _logistic().fit(X, y)
            out.append(oof)
        return out[0], out[1]

    def predict(self, J):
        X = _design(J)
        return tuple(self.models[s].predict_proba(X)[:, 1] for s in ("obv", "rev"))

    def save(self, path):
        import joblib
        joblib.dump({"models": self.models, "kind": "two-sided joint model"}, path)

    @classmethod
    def load(cls, path):
        """Uses pickle through joblib: load only files you trust."""
        import joblib
        m = cls()
        m.models = joblib.load(path)["models"]
        return m


def apply_model(pairs, coin_of, model, p_col="p", group_col="type"):
    """Joint probabilities for a study's scored pairs (key_a, key_b, side, group_col, p_col); coin_of maps image keys
    to specimens. Pairs whose coins lack the other side's score keep p_col."""
    d = pairs.assign(coin_a=pairs.key_a.map(coin_of), coin_b=pairs.key_b.map(coin_of))
    J = table(d, p_col, group_col)
    if not len(J):
        return d[p_col].astype(float).values
    qo, qr = model.predict(J)
    return write_back(d, J, qo, qr, p_col)


def write_back(pairs, J, q_obv, q_rev, p_col="p"):
    """Per-row probabilities: the joint value for coin pairs in J, p_col for the others."""
    d = pairs.copy()
    d["cp"] = coin_pair(d)
    q = d[p_col].astype(float).values.copy()
    qo, qr = pd.Series(q_obv, index=J.index), pd.Series(q_rev, index=J.index)
    for side, s in (("obv", qo), ("rev", qr)):
        m = ((d.side == side) & d.cp.isin(J.index)).values
        q[m] = s.loc[d.loc[m, "cp"]].values
    return q


def labelled_pairing(pairs, label_col="same_die"):
    """P(same obverse | same reverse) among coin pairs with both sides labelled, for checking the EM estimate."""
    d = pairs.copy()
    d["cp"] = coin_pair(d)
    o = d[d.side == "obv"].drop_duplicates("cp").set_index("cp")[label_col].astype(bool)
    r = d[d.side == "rev"].drop_duplicates("cp").set_index("cp")[label_col].astype(bool)
    both = o.index.intersection(r.index)
    o, r = o.loc[both], r.loc[both]
    return float((o & r).sum() / max(1, r.sum())), float((o & r).sum() / max(1, o.sum()))
