import numpy as np
import pandas as pd
import pytest

from diestudy import calibrate


def _pairs(seed=0, groups=8, per=300):
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(groups):
        y = rng.random(per) < 0.12
        s = rng.normal(0, 1, per) + 2.0 * y + 0.3 * g  # groups differ in score level, as types do
        frames.append(pd.DataFrame({
            "n_inliers": np.round(np.exp(1 + s.clip(-2, 4))), "inlier_ratio": (0.3 + 0.1 * s).clip(0, 1),
            "ssim_dist": 1.2 - 0.05 * s, "cs_mean": 0.1 * s, "ncc": 0.1 * s + rng.normal(0, 0.1, per),
            "hp_ncc": 0.15 * s, "search_corr": 0.3 + 0.05 * s, "g_inliers": np.round(np.exp(2 + s.clip(-2, 4))),
            "g_ratio": (0.2 + 0.1 * s).clip(0, 1), "patch_agree": (0.3 + 0.1 * s).clip(0, 1), "y": y, "g": g}))
    return pd.concat(frames, ignore_index=True)


def test_probabilities_of_a_group_ignore_its_own_labels():
    df = _pairs()
    p1 = calibrate.LinkModel().fit(df, df.y, df.g)
    df2 = df.copy()
    m = df2.g == 0
    df2.loc[m, "y"] = np.random.default_rng(1).permutation(df2.loc[m, "y"].values)
    p2 = calibrate.LinkModel().fit(df2, df2.y, df2.g)
    assert np.allclose(p1[m], p2[m])


def test_leak_check_catches_an_in_sample_map():
    """Positive control: the same check fails on the old recipe (isotonic map fitted on every row)."""
    def in_sample(df):
        X, y, g = calibrate.design(df), df.y.values.astype(int), df.g.values
        oof = calibrate._oof_scores(X, y, g, 5)
        return calibrate._iso().fit(oof, y).predict(oof)
    df = _pairs()
    df2 = df.copy()
    m = df2.g == 0
    df2.loc[m, "y"] = np.random.default_rng(1).permutation(df2.loc[m, "y"].values)
    assert not np.allclose(in_sample(df)[m], in_sample(df2)[m])


def test_nested_probabilities_are_calibrated():
    df = _pairs(seed=3, groups=10, per=600)
    p = calibrate.LinkModel().fit(df, df.y, df.g)
    rel = calibrate.reliability(p, df.y, bins=5)
    big = rel[rel.n >= 200]
    assert (big.mean_p - big.observed).abs().max() < 0.06


def test_missing_feature_values_are_refused():
    df = _pairs(groups=3, per=50)
    df.loc[3, "hp_ncc"] = np.nan
    with pytest.raises(ValueError, match="hp_ncc"):
        calibrate.design(df)


def test_logistic_gives_the_fit_of_the_old_penalty_parameter():
    """scikit-learn 1.10 renamed the penalty C to alpha = 1 / C and 1.14 drops C. Where both names exist they must give
    the same fit."""
    import inspect
    import warnings

    from sklearn.linear_model import LogisticRegression
    if "C" not in inspect.signature(LogisticRegression).parameters:
        pytest.skip("this scikit-learn has no C to compare with")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x @ np.array([1.0, -0.5, 0.2]) + rng.normal(size=200) > 0).astype(int)
    new = calibrate.logistic(0.5, max_iter=5000).fit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        old = LogisticRegression(C=0.5, max_iter=5000).fit(x, y)
    assert np.allclose(new.coef_, old.coef_, atol=1e-6) and np.allclose(new.intercept_, old.intercept_, atol=1e-6)
    other = calibrate.logistic(0.005, max_iter=5000).fit(x, y)
    assert not np.allclose(other.coef_, old.coef_, atol=1e-3)  # control: another penalty gives another fit
