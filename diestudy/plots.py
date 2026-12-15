"""Small SVG figures for the report: the die accumulation curve and the coins-per-die distribution.

The accumulation curve (dies seen as coins are added in random order) is the die student's check on how complete
a sample is; the dashed line is what Esty's geometric model expects for the estimated number of dies. The
coins-per-die bars compare the observed frequencies with the same model.
"""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import estimate  # noqa: E402


def _svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.find("<svg"):]


def accumulation(labels, D_hat, title="", perms=60, seed=0):
    labels = list(labels)
    n = len(labels)
    rng = np.random.default_rng(seed)
    curves = np.zeros((perms, n))
    for p in range(perms):
        seen = set()
        for i, j in enumerate(rng.permutation(n)):
            seen.add(labels[j])
            curves[p, i] = len(seen)
    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=100)
    ax.fill_between(x, np.quantile(curves, 0.1, 0), np.quantile(curves, 0.9, 0), color="#9ccfd8", alpha=0.6, lw=0)
    ax.plot(x, curves.mean(0), color="#2a6f7a", lw=1.6, label="observed (mean of random orders)")
    if np.isfinite(D_hat):
        ax.plot(x, [estimate.expected_seen(D_hat, k) for k in x], "--", color="#c0392b", lw=1.2,
                label="geometric model, D = %.0f" % D_hat)
    ax.set_xlabel("coins")
    ax.set_ylabel("dies seen")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _svg(fig)


def coins_per_die(labels, D_hat, title="", max_k=8):
    from collections import Counter
    counts = Counter(Counter(labels).values())
    ks = np.arange(1, max_k + 1)
    obs = [counts.get(k, 0) for k in ks[:-1]] + [sum(v for c, v in counts.items() if c >= max_k)]
    n = len(list(labels))
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=100)
    ax.bar(ks - 0.2, obs, width=0.4, color="#f2c14e", label="observed dies")
    if np.isfinite(D_hat) and D_hat > 1:
        # geometric model: share of dies seen k times, by simulation at the estimated D
        rng = np.random.default_rng(1)
        sims = []
        for _ in range(200):
            w = rng.gamma(1.0, 1.0, int(round(D_hat)))
            h = rng.multinomial(n, w / w.sum())
            h = h[h > 0]
            sims.append([np.sum(h == k) for k in ks[:-1]] + [np.sum(h >= max_k)])
        ax.bar(ks + 0.2, np.mean(sims, 0), width=0.4, color="#c0392b", alpha=0.6, label="model expectation")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks[:-1]] + ["%d+" % max_k])
    ax.set_xlabel("coins per die")
    ax.set_ylabel("dies")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _svg(fig)
