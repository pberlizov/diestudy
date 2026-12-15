import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from diestudy import joint


def _simulate(pi, n=40000, sep=2.0, base=0.05, seed=0):
    """Coin pairs with planted die relations; each side's score is Gaussian, turned into a probability calibrated
    at `base` as the link model's are."""
    rng = np.random.default_rng(seed)
    s = rng.choice(4, size=n, p=pi)
    O, R = (s >= 2).astype(int), (s % 2).astype(int)
    odds = base / (1 - base)

    def prob(x):
        lr = np.exp(sep * x - sep ** 2 / 2)
        return lr * odds / (1 + lr * odds)
    return O, R, prob(rng.normal(sep * O, 1)), prob(rng.normal(sep * R, 1))


def test_em_recovers_planted_pairing_and_the_joint_posterior_gains():
    pi = np.array([0.975, 0.005, 0.005, 0.015])  # P(same obverse | same reverse) = 0.75
    O, R, po, pr = _simulate(pi)
    lo, lr = joint.likelihood_ratio(po, 0.05), joint.likelihood_ratio(pr, 0.05)
    est = joint.fit_prior(lo, lr)
    assert abs(joint.pairing(est)[0] - 0.75) < 0.08, est
    qo, qr = joint.posterior(lo, lr, est)
    assert average_precision_score(O, qo) > average_precision_score(O, po) + 0.05
    assert average_precision_score(R, qr) > average_precision_score(R, pr) + 0.05


def test_independent_sides_are_left_alone():
    mo = mr = 0.02
    pi = np.array([(1 - mo) * (1 - mr), (1 - mo) * mr, mo * (1 - mr), mo * mr])
    O, R, po, pr = _simulate(pi, seed=1)
    lo, lr = joint.likelihood_ratio(po, 0.05), joint.likelihood_ratio(pr, 0.05)
    qo, qr = joint.posterior(lo, lr, joint.fit_prior(lo, lr))
    assert abs(roc_auc_score(O, qo) - roc_auc_score(O, po)) < 0.005
    assert abs(roc_auc_score(R, qr) - roc_auc_score(R, pr)) < 0.005


def test_combine_matches_coin_pairs_across_sides_in_either_order():
    rows = [("c1", "c2", "obv", 0.3), ("c2", "c1", "rev", 0.99), ("c1", "c3", "obv", 0.3), ("c3", "c4", "rev", 0.01)]
    df = pd.DataFrame(rows, columns=["coin_a", "coin_b", "side", "p"]).assign(issue="I")
    pairs = pd.concat([df] + [pd.DataFrame({"coin_a": ["x%d" % i], "coin_b": ["y%d" % i], "side": [s], "p": [0.01],
                                            "issue": ["I"]}) for i in range(300) for s in ("obv", "rev")])
    out, priors = joint.combine(pairs, base=0.05)
    q = out.set_index(["coin_a", "coin_b", "side"]).q
    assert q[("c1", "c2", "obv")] > 0.3  # a near-certain reverse link lifts the obverse link
    assert q[("c1", "c3", "obv")] == 0.3  # no reverse scored for this coin pair: unchanged
    assert q[("c3", "c4", "rev")] == 0.01
    assert set(priors) == {None, "I"}


def test_fitted_model_round_trip_and_study_application(tmp_path):
    pi = np.array([0.975, 0.005, 0.005, 0.015])
    O, R, po, pr = _simulate(pi, n=20000, seed=4)
    J = pd.DataFrame({"group": np.arange(len(O)) % 7, "p_obv": po, "p_rev": pr, "y_obv": O, "y_rev": R})
    m = joint.JointModel()
    qo, qr = m.fit(J)
    assert average_precision_score(R, qr) > average_precision_score(R, pr) + 0.03
    path = str(tmp_path / "joint.joblib")
    m.save(path)
    m2 = joint.JointModel.load(path)
    pairs = pd.DataFrame({"key_a": ["k1", "k3", "k1"], "key_b": ["k2", "k4", "k5"], "side": ["obv", "rev", "obv"],
                          "type": "T", "p": [0.4, 0.99, 0.4]})
    coin_of = {"k1": "c1", "k2": "c2", "k3": "c1", "k4": "c2", "k5": "c5"}  # k1/k3 and k2/k4: two sides of c1, c2
    q = joint.apply_model(pairs, coin_of, m2)
    assert q[0] > 0.4 and q[2] == 0.4  # c1-c2 obverse lifted by a strong reverse link; c1-c5 has no reverse
