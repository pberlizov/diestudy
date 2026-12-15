"""Export the shipped link models from joblib (pickle) to plain JSON, and check that the JSON gives the same
probabilities.

    python tools/export_link_models.py diestudy/models/link_photo.joblib [...]

For each file: loads it with scikit-learn, writes NAME.json beside it, reloads the JSON (no scikit-learn objects) and
compares decision scores and probabilities on 20,000 random feature rows around the training means, plus every knot
of the isotonic map. Stops with an error if any probability differs by more than 1e-12 or any score by more than
1e-9 relative. A planted control (one weight changed by 1e-6) must fail the same comparison.
"""
import json
import sys

import numpy as np
import pandas as pd

from diestudy import calibrate

ROWS, P_TOL, S_TOL = 20000, 1e-12, 1e-9


def _frame(columns, X):
    """A pairs table whose design() gives X back (derived columns are stored as their raw counts)."""
    d = {}
    for c, v in zip(columns, X.T):
        if c in calibrate._DERIVED:
            d[calibrate._DERIVED[c]] = np.expm1(v)
        else:
            d[c] = v
    return pd.DataFrame(d)


def _rows(lin, columns, rng):
    mean, scale = np.asarray(lin["mean"]), np.asarray(lin["scale"])
    X = mean + scale * rng.normal(0, 2, (ROWS, len(mean)))
    if "iso_x" in lin:  # put scores exactly on the isotonic knots too, by moving the first feature
        knots = np.asarray(lin["iso_x"])
        coef = np.asarray(lin["coef"])
        j = int(np.argmax(np.abs(coef)))
        base = mean.copy()
        Xk = np.tile(base, (len(knots), 1))
        s0 = lin["intercept"]
        Xk[:, j] = mean[j] + scale[j] * (knots - s0) / coef[j]
        X = np.vstack([X, Xk])
    for i, c in enumerate(columns):
        if c in calibrate._DERIVED:
            X[:, i] = np.maximum(X[:, i], 0.0)
    return X


def compare(a, b, df):
    sa, sb = a.score(df), b.score(df)
    pa, pb = a.predict(df), b.predict(df)
    ds = float(np.max(np.abs(sa - sb) / np.maximum(1.0, np.abs(sa))))
    dp = float(np.max(np.abs(pa - pb)))
    return ds, dp


def main(paths):
    rng = np.random.default_rng(20261215)
    bad = 0
    for path in paths:
        old = calibrate.LinkModel.load(path)
        out = path.rsplit(".", 1)[0] + ".json"
        old.save(out)
        new = calibrate.LinkModel.load(out)
        assert new.model is None and new.iso is None, "the JSON model still holds scikit-learn objects"
        df = _frame(new.columns, _rows(new._lin, new.columns, rng))
        ds, dp = compare(old, new, df)
        planted = json.load(open(out))
        planted["coef"][0] += 1e-6 * max(1.0, abs(planted["coef"][0]))
        ctl = calibrate.LinkModel.from_dict(planted)
        cs, cp = compare(old, ctl, df)
        ok = ds <= S_TOL and dp <= P_TOL
        caught = cs > S_TOL or cp > P_TOL
        bad += (not ok) + (not caught)
        print("%s -> %s: %d rows, max score diff %.2e, max probability diff %.2e: %s; planted control %s"
              % (path, out, len(df), ds, dp, "PASS" if ok else "FAIL", "CAUGHT" if caught else "NOT CAUGHT"))
    if bad:
        sys.exit("export check FAILED")


if __name__ == "__main__":
    main(sys.argv[1:])
