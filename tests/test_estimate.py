"""Bar B2: estimators reproduce published numbers, and intervals cover the truth in simulation."""
import numpy as np
import pytest

from diestudy import estimate


def test_esty2011_published_example():
    # A published die study reports n=188 coins, d=55 obverse dies, D_est 77 with Esty's 2011 formula.
    assert int(estimate.esty2011(188, 55)) == 77
    assert int(estimate.moment_estimate(188, 55, k=1.0)) == 77


def test_good_coverage():
    g = estimate.good(100, 40, 20)
    assert abs(g["coverage"] - 0.8) < 1e-12
    assert abs(g["D"] - 50.0) < 1e-9


def test_counts():
    c = estimate.counts(["a", "a", "b", "c", "c", "c", "d"])
    assert c == {"n": 7, "d": 4, "d1": 2, "d2": 1}


def test_moment_matches_simulation_mean():
    rng = np.random.default_rng(1)
    for D, n in [(40, 30), (120, 200), (300, 150)]:
        sim = estimate.simulate_seen(D, n, 1.0, 3000, rng).mean()
        assert abs(sim - estimate.expected_seen(D, n, 1.0)) / sim < 0.02


def test_interval_coverage_simulated(studies=60):
    """Planted truth: D dies with exponential outputs; the 95% interval must cover D in >= 90% of studies."""
    rng = np.random.default_rng(7)
    hit = 0
    for i in range(studies):
        D = int(rng.choice([40, 120, 300]))
        n = int(D * rng.choice([0.6, 1.5]))
        w = rng.gamma(1.0, 1.0, D)
        labels = np.repeat(np.arange(D), rng.multinomial(n, w / w.sum()))
        lo, hi = estimate.neyman_interval(n, len(set(labels.tolist())), k=1.0, sims=300, rng=rng)
        hit += lo <= D <= hi
    assert hit / studies >= 0.90, hit / studies


def test_all_singletons_is_not_estimable_and_does_not_crash():
    out = estimate.estimate_with_link_uncertainty([["a", "b", "c"], ["a", "b", "c"]], sims=20)
    assert out["D_hi"] == float("inf") and "not estimable" in out["note"]
    e = estimate.estimate(["a", "b", "c"])
    assert e["D_esty2011"] == float("inf")


def test_link_uncertainty_widens_interval():
    rng = np.random.default_rng(3)
    base = list(np.repeat(np.arange(30), 3))
    noisy = []
    for _ in range(20):  # some merges and splits, as doubtful links would produce
        lab = np.array(base)
        flip = rng.random(len(lab)) < 0.15
        lab[flip] = rng.integers(100, 200, flip.sum())
        noisy.append(lab.tolist())
    a = estimate.estimate_with_link_uncertainty([base], sims=200)
    b = estimate.estimate_with_link_uncertainty(noisy, sims=200)
    assert (b["D_hi"] - b["D_lo"]) > (a["D_hi"] - a["D_lo"])


def test_new_dies_when_the_sample_grows():
    from diestudy import estimate
    n, d = 188, 55  # Esty's published example
    D = estimate.moment_estimate(n, d)
    more = estimate.new_dies(n, d, n)
    assert 0 < more < D - d  # doubling the sample shows some, never all, of the unseen dies
    assert estimate.new_dies(n, d, 0) == pytest.approx(0, abs=1e-6)
    assert estimate.new_dies(n, d, 10 * n) > more


def test_recalibration_learns_a_shift_and_never_reverses_the_order():
    from diestudy import adapt
    rng = np.random.default_rng(0)
    same = rng.random(200) < 0.4
    p = np.where(same, 0.2, 0.02) * rng.uniform(0.8, 1.2, 200)  # true links scored far too low
    fit = adapt.recalibration(p, same)
    q = adapt.apply(p, fit)
    assert q[same].mean() > 0.5 > q[~same].mean()
    assert (np.argsort(q, kind="stable") == np.argsort(p, kind="stable")).all()
    assert adapt.recalibration(p[:20], same[:20]) is None  # too few answers
    assert adapt.recalibration(p, np.ones(200, bool)) is None  # one kind of answer only
