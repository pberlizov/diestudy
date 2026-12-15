"""Link models stored as plain JSON give the probabilities of the scikit-learn models they came from."""
import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

from diestudy import calibrate

MODELS = os.path.join(os.path.dirname(calibrate.__file__), "models")


def _pairs(n, rng):
    d = {calibrate._DERIVED.get(c, c): rng.gamma(2.0, 3.0, n) if c in calibrate._DERIVED else rng.normal(0, 1, n)
         for c in calibrate.COLUMNS}
    df = pd.DataFrame(d)
    y = (df["ncc"] + 0.5 * df["hp_ncc"] + rng.normal(0, 1, n) > 0.8).astype(int).to_numpy()
    groups = np.repeat(np.arange(n // 50), 50)[:n]
    return df, y, groups


def test_json_round_trip_matches_sklearn(tmp_path):
    rng = np.random.default_rng(3)
    df, y, groups = _pairs(1000, rng)
    lm = calibrate.LinkModel()
    lm.fit(df, y, groups)
    lm.setting = {"linkage": "average", "threshold": 0.2}
    path = str(tmp_path / "m.json")
    lm.save(path)
    back = calibrate.LinkModel.load(path)
    assert back.model is None and back.iso is None
    test, _, _ = _pairs(5000, np.random.default_rng(4))
    assert np.max(np.abs(back.score(test) - lm.score(test))) < 1e-9
    assert np.max(np.abs(back.predict(test) - lm.predict(test))) < 1e-12
    assert back.setting == lm.setting and back.columns == lm.columns and back.report == lm.report


def test_json_without_isotonic_map_uses_the_logistic(tmp_path):
    rng = np.random.default_rng(5)
    df, y, _ = _pairs(400, rng)
    lm = calibrate.LinkModel()
    lm.fit(df, y, np.zeros(len(y)))  # one group: no out-of-fold scores, no isotonic map
    assert lm.iso is None
    lm.save(str(tmp_path / "m.json"))
    back = calibrate.LinkModel.load(str(tmp_path / "m.json"))
    assert "iso_x" not in back._lin
    assert np.max(np.abs(back.predict(df) - lm.predict(df))) < 1e-12


def test_json_refuses_other_files(tmp_path):
    rng = np.random.default_rng(6)
    df, y, groups = _pairs(500, rng)
    lm = calibrate.LinkModel()
    lm.fit(df, y, groups)
    d = lm.to_dict()
    with pytest.raises(ValueError, match="format"):
        calibrate.LinkModel.from_dict({**d, "format": "something else"})
    with pytest.raises(ValueError, match="weights"):
        calibrate.LinkModel.from_dict({**d, "coef": d["coef"][:-1]})


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(MODELS, "link_*.json"))))
def test_shipped_models_are_json_and_give_probabilities(path):
    back = calibrate.LinkModel.load(path)
    assert back.model is None
    assert back.setting and back.setting["linkage"] in ("average", "single", "complete")
    lin = back._lin
    mean, scale, coef = (np.asarray(lin[k], float) for k in ("mean", "scale", "coef"))
    # sweep one non-derived feature so the score runs across the isotonic map's whole range and beyond
    j = max((i for i, c in enumerate(back.columns) if c not in calibrate._DERIVED), key=lambda i: abs(coef[i]))
    lo, hi = (lin["iso_x"][0], lin["iso_x"][-1]) if "iso_x" in lin else (-6.0, 6.0)
    s = np.linspace(lo - 1, hi + 1, 2001)
    X = np.tile(mean, (len(s), 1))
    X[:, j] = mean[j] + scale[j] * (s - lin["intercept"]) / coef[j]
    df = pd.DataFrame({calibrate._DERIVED.get(c, c): np.expm1(np.maximum(v, 0)) if c in calibrate._DERIVED else v
                       for c, v in zip(back.columns, X.T)})
    assert np.allclose(back.score(df), s, atol=1e-6)
    p = back.predict(df)
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) >= -1e-15)  # monotone in the score
    assert p[0] < 0.05 and p[-1] > 0.5


def test_package_ships_no_pickles():
    assert not glob.glob(os.path.join(MODELS, "*.joblib"))
    assert len(glob.glob(os.path.join(MODELS, "link_*.json"))) == 4
    for path in glob.glob(os.path.join(MODELS, "link_*.json")):
        assert json.load(open(path))["format"] == calibrate.FORMAT
