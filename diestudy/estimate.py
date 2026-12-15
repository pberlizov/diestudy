"""Estimating the original number of dies and the size of a coinage.

Point estimates
- Good's coverage C = 1 - d1/n (share of the coinage struck by dies already seen) and D = d / C.
- Esty (2011) geometric model, his recommended estimate: D = n d / (n - d). It follows from assuming die outputs vary
  like an exponential distribution (gamma shape k = 1): then E[d] = D n / (n + D - 1), which inverts to
  D = d (n - 1) / (n - d) ~ n d / (n - d).
- For other shapes k the same moment equation is solved numerically.

Intervals
- Neyman interval under the model: the set of D for which the observed d is not in either 2.5% tail of the d that
  D would produce. Simulated, so it holds for small samples too.
- Link uncertainty: given sampled die clusterings (for example from calibrated link probabilities), the interval
  is taken over the pooled simulated estimates, so doubtful links widen it.

Coinage size = dies x coins per die, with the coins-per-die range left to the user (estimates in the literature
range widely and are debated).
"""
from collections import Counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def counts(labels):
    """labels: iterable of die ids, one per coin. Returns n, d, d1, d2."""
    c = Counter(labels)
    v = list(c.values())
    return {"n": int(sum(v)), "d": len(v), "d1": sum(1 for x in v if x == 1), "d2": sum(1 for x in v if x == 2)}


def good(n, d, d1):
    C = 1.0 - d1 / n
    return {"coverage": C, "D": d / C if C > 0 else float("inf")}


def esty2011(n, d):
    return n * d / (n - d) if n > d else float("inf")


def expected_seen(D, n, k=1.0):
    """E[d] when D dies have gamma(k) outputs and n coins are drawn: D (1 - E[(1-p)^n]), p ~ Beta(k, (D-1)k)."""
    if D <= 1:
        return 1.0
    a, b = k, (D - 1) * k
    log_e = gammaln(b + n) + gammaln(a + b) - gammaln(b) - gammaln(a + b + n)
    return D * (1.0 - np.exp(log_e))


def moment_estimate(n, d, k=1.0):
    """Solve expected_seen(D) = d for D (continuous)."""
    if d >= n:
        return float("inf")
    if d <= 1:
        return 1.0
    f = lambda D: expected_seen(D, n, k) - d
    hi = max(2.0 * d, 10.0)
    while f(hi) < 0:
        hi *= 2
        if hi > 1e9:
            return float("inf")
    return brentq(f, d, hi)


def simulate_seen(D, n, k=1.0, sims=2000, rng=None):
    """Simulated number of distinct dies seen among n coins, D dies with gamma(k) outputs."""
    rng = rng or np.random.default_rng(0)
    D = int(round(D))
    out = np.empty(sims, np.int64)
    for s in range(sims):
        w = rng.gamma(k, 1.0, D)
        hits = rng.multinomial(n, w / w.sum())
        out[s] = int((hits > 0).sum())
    return out


def neyman_interval(n, d, k=1.0, level=0.95, sims=1500, rng=None):
    """Smallest and largest D whose simulated d puts the observed d outside neither tail."""
    rng = rng or np.random.default_rng(0)
    alpha = (1 - level) / 2
    point = moment_estimate(n, d, k)
    if not np.isfinite(point):
        return d, float("inf")

    def tail_hi(D):   # P(d* >= d_obs | D)
        return float((simulate_seen(D, n, k, sims, rng) >= d).mean())

    def tail_lo(D):   # P(d* <= d_obs | D)
        return float((simulate_seen(D, n, k, sims, rng) <= d).mean())

    lo_D = d
    grid = np.unique(np.round(np.geomspace(max(d, 1), max(point, d + 1), 30))).astype(int)
    for D in grid:
        if tail_hi(D) >= alpha:
            lo_D = int(D)
            break
    hi_D = int(point)
    step = max(1, int(point * 0.1))
    D = int(np.ceil(point))
    while D < 50 * point + 1000:
        if tail_lo(D) < alpha:
            hi_D = D
            break
        D += step
        step = max(1, int(step * 1.3))
    return lo_D, hi_D


def new_dies(n, d, more, k=1.0):
    """Dies not yet seen that `more` further coins of the issue would be expected to show, under the same model."""
    D = moment_estimate(n, d, k)
    if not np.isfinite(D):
        return float("nan")
    return float(expected_seen(D, n + more, k) - d)


def estimate(labels, k=1.0, level=0.95, sims=1500):
    """Die counts of a sample and estimates of the issue's original dies. Also, for planning: the share of the
    estimated dies already seen, and how many new dies doubling the sample would be expected to show."""
    c = counts(labels)
    g = good(c["n"], c["d"], c["d1"])
    lo, hi = neyman_interval(c["n"], c["d"], k, level, sims)
    D_m = moment_estimate(c["n"], c["d"], k)
    return dict(c, coverage=g["coverage"], D_good=g["D"], D_esty2011=esty2011(c["n"], c["d"]),
                D_moment=D_m, D_lo=lo, D_hi=hi, k=k, level=level,
                share_dies_seen=c["d"] / D_m if np.isfinite(D_m) and D_m > 0 else float("nan"),
                new_dies_if_doubled=new_dies(c["n"], c["d"], c["n"], k))


def estimate_with_link_uncertainty(label_samples, k=1.0, level=0.95, sims=400, rng=None):
    """label_samples: list of die-label lists (one per sampled clustering of the same coins). Pools simulated
    point estimates across samples so the interval carries both sampling and linking uncertainty."""
    rng = rng or np.random.default_rng(0)
    pooled, points = [], []
    for labels in label_samples:
        c = counts(labels)
        Dhat = moment_estimate(c["n"], c["d"], k)
        points.append(Dhat)
        if not np.isfinite(Dhat):
            continue
        dsim = simulate_seen(Dhat, c["n"], k, sims, rng)
        pooled += [moment_estimate(c["n"], int(x), k) for x in dsim]
    pooled = np.array([x for x in pooled if np.isfinite(x)])
    a = (1 - level) / 2
    if len(pooled) == 0:  # every coin on its own die in every sample: no repeat, so no finite estimate
        return {"D_median": float("inf"), "D_lo": float("nan"), "D_hi": float("inf"), "samples": len(label_samples),
                "note": "not estimable: no die is seen twice"}
    return {"D_median": float(np.median(points)), "D_lo": float(np.quantile(pooled, a)),
            "D_hi": float(np.quantile(pooled, 1 - a)), "samples": len(label_samples)}


def coinage_size(D, D_lo, D_hi, coins_per_die=(10000, 30000)):
    lo_c, hi_c = coins_per_die
    return {"coins_low": D_lo * lo_c, "coins_mid": D * (lo_c + hi_c) / 2, "coins_high": D_hi * hi_c,
            "coins_per_die": coins_per_die}
