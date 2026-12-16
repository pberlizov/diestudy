"""diestudy.ranking gives exactly the decisions of the research replays it was ported from.

The reference functions below are frozen copies of the research code the registered reads ran (kept in the private
research repository: shortlist_dev.py maxmin, guided_dense and tiered; pass2x2.py replay, the expansion pairs and the
p_c and p_xh values of rule xhstop_maxrank; b75_ranked.py guided and its score dictionary; b90_rerank.py top3;
online_dev.py's guided_online under max|embmean, soft:1.0|embmean and the die-pair prior), so any change in the library
that moves a decision fails here.
"""
from collections import defaultdict

import numpy as np
import pytest

from diestudy import ranking

torch = pytest.importorskip("torch")


# ---- frozen reference (research code at dd64d71) ----
def ref_maxmin(D, dev, chunk=8):
    X = torch.from_numpy(D).to(dev)
    M = torch.zeros_like(X)
    for i0 in range(0, X.shape[0], chunk):
        a = X[i0:i0 + chunk, :, None]
        M[i0:i0 + chunk] = torch.minimum(a, X[None]).amax(dim=1)
    M.fill_diagonal_(0)
    return M.cpu().numpy()


def ref_guided_dense(order, dies, R, T, cut=0.5):
    members, first = defaultdict(list), {}
    out = {"decisions": 0, "misses": 0, "miss_cost": 0}
    for n_i, (i, d) in enumerate(zip(order, dies)):
        if members:
            ks = list(members)
            r = np.array([R[i, members[k]].max() for k in ks])
            s = np.array([T[i, members[k]].max() for k in ks])
            o = sorted(range(len(ks)), key=lambda x: (-r[x], first[ks[x]]))
            n, found = 0, False
            for x in o:
                if n >= 1 and s[x] < cut:
                    break
                n += 1
                if ks[x] == d:
                    found = True
                    break
            out["decisions"] += n
            if not found and d in members:
                extra = [ks[x] for x in o].index(d) + 1 - n
                out["decisions"] += extra
                out["misses"] += 1
                out["miss_cost"] += n + extra
        if d not in first:
            first[d] = n_i
        members[d].append(i)
    return out


def ref_online_embmean(order, dies, R, T, E, cut=0.5):
    """online_dev.py's guided_online under rank mode max|embmean (B112), frozen: die_scores, die_order and the
    decision loop, without refits, greedy order or details."""
    def die_scores(Ri, members, ks, aux):
        out, key = np.empty(len(ks)), np.zeros(len(ks))
        for j, k in enumerate(ks):
            v = Ri[members[k]]
            out[j] = v.max()
            c = aux["emb"][members[k]]
            key[j] = c.mean()
        return out, key

    def die_order(r, key, ages):
        return sorted(range(len(r)), key=lambda x: (-r[x], -key[x], ages[x]))

    members, first = defaultdict(list), {}
    out = {"decisions": 0, "misses": 0, "miss_cost": 0}
    aux = {"emb": E}
    for n_i, (i, d) in enumerate(zip(order, dies)):
        if members:
            ks = list(members)
            auxi = {k: v[i] for k, v in aux.items()}
            ages = [first[k] for k in ks]
            r, key = die_scores(R[i], members, ks, auxi)
            s = np.array([T[i, members[k]].max() for k in ks])
            o = die_order(r, key, ages)
            n, found = 0, False
            for x in o:
                if n >= 1 and s[x] < cut:
                    break
                n += 1
                if ks[x] == d:
                    found = True
                    break
            c = n
            if not found and d in members:
                extra = [ks[x] for x in o].index(d) + 1 - n
                c += extra
                out["misses"] += 1
                out["miss_cost"] += n + extra
            out["decisions"] += c
        if d not in first:
            first[d] = n_i
        members[d].append(i)
    return out


def ref_tiered(L, listed, C):
    lo = L[listed].min() if listed.any() else 0.0
    return np.where(L > lo, 2.0 + L, (C + 1.0) / 2.0)


def ref_replay(Dstop, Drank, Lrank, C, order, dies, dev):
    M = np.maximum(Drank, ref_maxmin(Drank, dev))
    return ref_guided_dense(order, dies, ref_tiered(M, Lrank | (M > 0), C), Dstop)


def ref_xhstop_maxrank(D, listed, cos, LH, XH, k):
    """pass2x2.one's expansion pairs, p_c and p_xh, and the xhstop_maxrank matrices."""
    from sklearn.isotonic import IsotonicRegression
    N = len(D)
    ia, ib = np.nonzero(np.triu(listed, 1))
    U = ~listed
    np.fill_diagonal(U, False)
    rank = np.argsort(-np.where(U, cos, -np.inf), axis=1, kind="stable")
    E = np.zeros((N, N), bool)
    E[np.repeat(np.arange(N), k), rank[:, :k].ravel()] = True
    E &= U
    E |= E.T
    ea, eb = np.nonzero(np.triu(E, 1))
    iso_c = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(cos[ia, ib], D[ia, ib])
    p_c = iso_c.predict(cos[ea, eb]).astype(np.float32)
    lv = ~np.isnan(LH[ia, ib])
    iso = lambda xv, yv: IsotonicRegression(out_of_bounds="clip", increasing=True).fit(xv, yv)  # noqa: E731
    p_xh = iso(LH[ia, ib][lv], D[ia, ib][lv]).predict(np.nan_to_num(XH[ea, eb], nan=-99)).astype(np.float32)
    Ds, Dr = D.copy(), D.copy()
    Ds[ea, eb] = Ds[eb, ea] = p_xh
    Dr[ea, eb] = Dr[eb, ea] = np.maximum(p_xh, p_c)
    return Ds, Dr, listed | E, E, p_xh, p_c


# ---- synthetic die studies ----
def ref_b75_guided(coins, dies, score, ranked_fix=True, cut=0.5):  # b75_ranked.py guided
    members, first = defaultdict(list), {}
    cost = miss = miss_cost = 0
    found_so_far = []
    for i, (c, d) in enumerate(zip(coins, dies)):
        s = score.get(c, {})
        ranked = sorted(((max((s.get(m, 0.0) for m in ms), default=0.0), first[k], k) for k, ms in members.items()),
                        key=lambda t: (-t[0], t[1]))
        if members:
            n, found = 0, False
            for p, _, k in ranked:
                if n >= 1 and p < cut:
                    break
                n += 1
                if k == d:
                    found = True
                    break
            cost += n
            if not found and d in members:
                miss += 1
                extra = ([k for _, _, k in ranked].index(d) + 1 - n) if ranked_fix else len(members)
                cost += extra
                miss_cost += n + extra
                found_so_far.append(len(members))
        if d not in first:
            first[d] = i
        members[d].append(c)
    return cost, miss, miss_cost, found_so_far


def ref_b90_top3(pairs_a, pairs_b, s, n):  # b90_rerank.py add_candidates + second_order, top3 only
    a, b = np.asarray(pairs_a, dtype=int), np.asarray(pairs_b, dtype=int)
    M = np.zeros((n, n))
    np.maximum.at(M, (a, b), s)
    M = np.maximum(M, M.T)
    np.fill_diagonal(M, 0.0)
    t3 = np.zeros_like(M)
    for i in range(n):
        m = np.minimum(M[i][:, None], M)
        k = min(3, n)
        t3[i] = np.partition(m, n - k, axis=0)[n - k:].mean(axis=0)
    return ((M + t3) / 2)[a, b]


def ref_b75_score(pairs_a, pairs_b, v):  # b75_ranked.py make_groups, the score of one group
    score = defaultdict(dict)
    for u, w, p in zip(pairs_a, pairs_b, v):
        score[u][w] = max(p, score[u].get(w, 0.0))
        score[w][u] = max(p, score[w].get(u, 0.0))
    return score


def study(seed, n_dies=25, N=140, listed_share=0.25):
    """Coins with true dies, link probabilities that mostly favour die-mates, a shortlist that misses some, a
    coarse screen and an embedding cosine both weakly informative, and network hmax values."""
    rng = np.random.default_rng(seed)
    die = rng.integers(0, n_dies, N)
    same = die[:, None] == die[None, :]
    noise = rng.random((N, N))
    noise = (noise + noise.T) / 2
    D = np.clip(np.where(same, 0.55 + 0.45 * noise, 0.6 * noise ** 3), 0, 1).astype(np.float32)
    listed = rng.random((N, N)) < listed_share
    listed = np.triu(listed, 1)
    listed = listed | listed.T
    D = np.where(listed, D, 0).astype(np.float32)
    np.fill_diagonal(D, 0)
    C = np.clip(np.where(same, 0.3, 0.0) + rng.normal(0, 0.25, (N, N)), -1, 1)
    C = ((C + C.T) / 2).astype(np.float32)
    cos = np.where(same, 0.5, 0.1) + rng.normal(0, 0.2, (N, N))
    cos = ((cos + cos.T) / 2).astype(np.float32)
    H = np.where(same, 2.0, -2.0) + rng.normal(0, 2.0, (N, N))
    H = (H + H.T) / 2
    H[rng.random((N, N)) < 0.05] = np.nan  # pass 1 could not score some pairs
    H = np.where(np.isnan(H) | np.isnan(H.T), np.nan, H)
    order = list(rng.permutation(N))
    return D, listed, C, cos, H, order, [int(die[i]) for i in order]


@pytest.mark.parametrize("seed", range(5))
def test_maxmin_matches_reference_exactly(seed):
    D = study(seed)[0]
    ref = ref_maxmin(D, torch.device("cpu"))
    assert np.array_equal(ranking.maxmin(D), ref)


def test_maxmin_numpy_path_matches_torch_path(monkeypatch):
    D = study(7)[0]
    with_torch = ranking.maxmin(D)
    import builtins
    real = builtins.__import__

    def no_torch(name, *a, **kw):
        if name == "torch":
            raise ImportError
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert np.array_equal(ranking.maxmin(D), with_torch)


@pytest.mark.parametrize("seed", range(8))
def test_simulate_matches_guided_dense(seed):
    D, listed, C, _, _, order, dies = study(seed)
    rng = np.random.default_rng(100 + seed)
    R = np.round(rng.random(D.shape) * 4) / 4  # many ties: the tie order (first appearance) must match too
    T = rng.random(D.shape)
    for cut in (0.5, 0.3, 0.9):
        assert ranking.simulate(order, dies, R, T, cut) == ref_guided_dense(order, dies, R, T, cut)


@pytest.mark.parametrize("seed", range(6))
def test_shortlist_rule_matches_b102_replay(seed):
    D, listed, C, _, _, order, dies = study(seed)
    R, T = ranking.shortlist_scores(D, listed, C)
    assert ranking.simulate(order, dies, R, T) == ref_replay(D, D, listed, C, order, dies, torch.device("cpu"))


def hard_small_study(seed, share):
    """A small set where some die-mates look unalike (a third of their pair scores cut to a fifth), so the review
    misses some coins."""
    D, listed, C, cos, H, order, dies = study(seed, N=90, listed_share=share)
    rng = np.random.default_rng(1000 + seed)
    cut = np.triu(rng.random(D.shape) < 1 / 3, 1)
    cut = cut | cut.T
    D = np.where(listed, np.where(cut, D * 0.2, D), 0.0).astype(np.float32)
    return D, listed, C, cos, H, order, dies


def test_small_set_planted_change_is_caught():
    """Plain pair scores in place of top3 move the counts on the same study."""
    D, listed, _, _, _, order, dies = hard_small_study(2, 1.0)
    R, T = ranking.small_set_scores(D, listed)
    assert ranking.simulate(order, dies, R, T) != ranking.simulate(order, dies, D, D)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("share", [1.0, 0.6])
def test_small_set_rule_matches_b90_top3_under_b75(seed, share):
    """Every pair scored (share 1.0), and a set where pass 1 left some pairs out (unlisted pairs score 0 and get no
    second-order value, as in the research read). Pairs are given in coin order, as the research pair files are."""
    D, listed, C, _, _, order, dies = hard_small_study(seed, share)
    ia, ib = np.nonzero(np.triu(listed, 1))
    v = ref_b90_top3(ia, ib, D[ia, ib].astype(np.float64), len(D))
    ref = ref_b75_guided(order, dies, ref_b75_score(ia, ib, v))
    R, T = ranking.small_set_scores(D, listed)
    got = ranking.simulate(order, dies, R, T)
    assert (got["decisions"], got["misses"], got["miss_cost"]) == ref[:3]
    assert ref[1] > 0  # misses happen, so the miss cost is compared too


@pytest.mark.parametrize("seed", range(6))
def test_xhstop_maxrank_matches_pass2x2(seed):
    D, listed, C, cos, H, order, dies = study(seed)
    LH = np.where(listed, H, np.nan)
    Ds, Dr, L, E_ref, pxh_ref, pc_ref = ref_xhstop_maxrank(D, listed, cos, LH, H, k=5)
    E = ranking.picks(cos, listed, k=5)
    assert np.array_equal(E, E_ref)
    p_xh, p_c = ranking.pick_values(D, listed, cos, E, LH, H)
    assert np.array_equal(p_xh, pxh_ref) and np.array_equal(p_c, pc_ref)
    R, T = ranking.large_set_scores(D, listed, C, cos, E, p_xh, p_c)
    assert ranking.simulate(order, dies, R, T) == ref_replay(Ds, Dr, L, C, order, dies, torch.device("cpu"))


def test_planted_change_is_caught():
    """The parity checks can fail: stop scores that never stop, or reversed ranks, move the counts.
    (Halving the stop scores does not, on this study: it turns asked questions into misses' searches one for one.)"""
    D, listed, C, _, _, order, dies = study(1)
    R, T = ranking.shortlist_scores(D, listed, C)
    base = ranking.simulate(order, dies, R, T)
    assert base["misses"] > 0
    assert ranking.simulate(order, dies, R, np.ones_like(T)) != base
    assert ranking.simulate(order, dies, -R, T) != base


@pytest.mark.parametrize("seed", range(6))
def test_tie_key_matches_b112_max_embmean(seed):
    """Large-set scores with plateaus (as isotonic values make them): the library's tie key orders tied dies as
    online_dev.py's max|embmean, and it changes the count against age order, so the comparison is not vacuous."""
    D, listed, C, cos, H, order, dies = study(seed)
    LH = np.where(listed, H, np.nan)
    E = ranking.picks(cos, listed, k=5)
    p_xh, p_c = ranking.pick_values(D, listed, cos, E, LH, H)
    R, T = ranking.large_set_scores(D, listed, C, cos, E, p_xh, p_c)
    R = np.round(R * 8) / 8  # coarse plateaus: many exact ties
    cos32 = cos.astype(np.float32)
    got = ranking.simulate(order, dies, R, T, tie=cos32, soft=0)
    assert got == ref_online_embmean(order, dies, R, T, cos32)
    assert got != ranking.simulate(order, dies, R, T)


def test_tie_key_planted_change_is_caught():
    """The tie key reversed (dissimilar dies first among ties) moves the count, and costs decisions."""
    D, listed, C, cos, H, order, dies = study(3)
    LH = np.where(listed, H, np.nan)
    E = ranking.picks(cos, listed, k=5)
    R, T = ranking.large_set_scores(D, listed, C, cos, E, *ranking.pick_values(D, listed, cos, E, LH, H))
    R = np.round(R * 8) / 8
    good = ranking.simulate(order, dies, R, T, tie=cos, soft=0)["decisions"]
    assert ranking.simulate(order, dies, R, T, tie=-cos, soft=0)["decisions"] > good


def test_placer_asks_first_die_always_and_stops_at_cut():
    R = np.array([[0, .9, .2], [.9, 0, .1], [.2, .1, 0]], float)
    T = np.array([[0, .4, .3], [.4, 0, .1], [.3, .1, 0]], float)
    p = ranking.Placer(R, T)
    assert p.candidates(0) == []
    p.place(1, "a")
    p.place(2, "b")
    c = p.candidates(0)
    assert [x[0] for x in c] == ["a", "b"] and c[0][3] is True and c[1][3] is False


# ---- frozen reference: online_dev.py at a301803 (e9ecebc2753d80ff, the code B114 and B115 ran) ----
def ref_die_scores(Ri, members, ks, mode, aux=None):
    base, _, tie = mode.partition("|")
    out, key = np.empty(len(ks)), np.zeros(len(ks))
    for j, k in enumerate(ks):
        v = Ri[members[k]]
        if base == "max":
            out[j] = v.max()
        elif base.startswith("soft:"):
            out[j] = v.max() + float(base[5:]) * aux["emb"][members[k]].mean()
        else:
            raise ValueError(mode)
        if tie:
            c = aux[tie.replace("mean", "")][members[k]]
            key[j] = c.mean() if tie.endswith("mean") else c.max()
    return out, key


def ref_guided_online(order, dk, R, T, cut=0.5, rank_mode="max", aux=None, pair=None):
    use_pair = rank_mode.startswith("pair+")
    if use_pair:
        rank_mode = rank_mode[5:]
    use_pair = use_pair and pair is not None
    pairs = defaultdict(set)
    members, first = defaultdict(list), {}
    out = {"decisions": 0, "misses": 0, "miss_cost": 0}
    for n_i, i in enumerate(order):
        d = dk[i]
        if members:
            ks = list(members)
            auxi = None if aux is None else {k: v[i] for k, v in aux.items()}
            ages = [first[k] for k in ks]
            r, key = ref_die_scores(R[i], members, ks, rank_mode, auxi)
            s = np.array([T[i, members[k]].max() for k in ks])
            o = sorted(range(len(r)), key=lambda x: (-r[x], -key[x], ages[x]))
            if use_pair and pair[i] is not None and pairs.get(pair[i]):
                P = pairs[pair[i]]
                o = [x for x in o if ks[x] in P] + [x for x in o if ks[x] not in P]
            n, found = 0, False
            for x in o:
                if n >= 1 and s[x] < cut:
                    break
                n += 1
                if ks[x] == d:
                    found = True
                    break
            c = n
            if not found and d in members:
                extra = [ks[x] for x in o].index(d) + 1 - n
                c += extra
                out["misses"] += 1
                out["miss_cost"] += n + extra
            out["decisions"] += c
        if d not in first:
            first[d] = n_i
        members[d].append(i)
        if use_pair and pair[i] is not None:
            pairs[pair[i]].add(d)
    return out


def plateau_study(seed):
    D, listed, C, cos, H, order, dies = study(seed)
    E = ranking.picks(cos, listed, k=5)
    LH = np.where(listed, H, np.nan)
    R, T = ranking.large_set_scores(D, listed, C, cos, E, *ranking.pick_values(D, listed, cos, E, LH, H))
    return np.round(R * 8) / 8, T, cos.astype(np.float32), order, dies


def obverse_dies(order, dies, seed, share=0.8, known=0.9, n_obv=12):
    """Each side's die on the coin's other side: a reverse die mostly pairs with one obverse die (share), shared by
    several reverse dies among n_obv obverse dies (None: one obverse die per reverse die), and some coins have no
    known obverse (known). Returns a list by side index."""
    rng = np.random.default_rng(seed + 100)
    N = len(order)
    home = {d: "o%d" % (d if n_obv is None else rng.integers(0, n_obv)) for d in set(dies)}
    pair = [None] * N
    for i, d in zip(order, dies):
        if rng.random() < known:
            pair[i] = home[d] if rng.random() < share else "x%d" % rng.integers(0, 12)  # a wrong label
    return pair


@pytest.mark.parametrize("seed", range(6))
def test_soft_matches_b114_soft_embmean(seed):
    """A large set's default ranking (tie matrix with soft 1.0) gives online_dev.py's soft:1.0|embmean decisions."""
    R, T, cos32, order, dies = plateau_study(seed)
    dk = dict(zip(order, dies))
    got = ranking.simulate(order, dies, R, T, tie=cos32)
    assert got == ref_guided_online(order, dk, R, T, rank_mode="soft:1.0|embmean", aux={"emb": cos32})


def test_soft_changes_the_count():
    """The soft score moves decisions on these studies, so the parity above is not vacuous."""
    moved = 0
    for seed in range(6):
        R, T, cos32, order, dies = plateau_study(seed)
        moved += ranking.simulate(order, dies, R, T, tie=cos32) != ranking.simulate(order, dies, R, T, tie=cos32,
                                                                                    soft=0)
    assert moved >= 3


def test_soft_planted_order():
    """online_dev.py's planted check: with soft 0.01, die 0 (2.501, mean cosine 0.1) and die 1 (2.500, 0.9) swap,
    and die 2 (0.9, cosine 1.0) stays last."""
    R = np.zeros((4, 4))
    R[3, :3] = [2.501, 2.500, 0.9]
    tie = np.zeros((4, 4))
    tie[3, :3] = [0.1, 0.9, 1.0]
    p = ranking.Placer(R, np.ones((4, 4)), tie=tie, soft=0.01)
    for i in range(3):
        p.place(i, i)
    assert [c[0] for c in p.candidates(3)] == [1, 0, 2]
    with pytest.raises(ValueError):
        ranking.Placer(R, R, soft=1.0)


def test_pair_prior_planted_toy():
    """online_dev.py's planted check: coin 3 (die B, obverse o2) ranks A, C, then its own B: 3 questions. Coin 1
    placed o2 with B, so the prior shows B first (1 question). Without the other side's dies nothing changes."""
    R, T = np.full((4, 4), 0.1), np.full((4, 4), 0.1)
    R[3, 0], R[3, 2], R[3, 1] = 2.9, 2.8, 2.1
    T[3, 0] = T[3, 2] = 0.9
    dies, pair = ["A", "B", "C", "B"], ["o1", "o2", "o3", "o2"]
    base = ranking.simulate([0, 1, 2], dies[:3], R, T)["decisions"]
    plain = ranking.simulate([0, 1, 2, 3], dies, R, T)["decisions"] - base
    prior = ranking.simulate([0, 1, 2, 3], dies, R, T, pair=pair)["decisions"] - base
    assert (plain, prior) == (3, 1)
    assert ranking.simulate([0, 1, 2, 3], dies, R, T, pair=[None] * 4) == ranking.simulate([0, 1, 2, 3], dies, R, T)


@pytest.mark.parametrize("seed", range(6))
def test_pair_prior_matches_b115(seed):
    """The die-pair prior gives online_dev.py's pair+MODE decisions on a large set (pair+soft:1.0|embmean, B115a)
    and a small one (pair+max, B115b), and it changes the count."""
    R, T, cos32, order, dies = plateau_study(seed)
    dk = dict(zip(order, dies))
    pair = obverse_dies(order, dies, seed)
    big = ranking.simulate(order, dies, R, T, tie=cos32, pair=pair)
    assert big == ref_guided_online(order, dk, R, T, rank_mode="pair+soft:1.0|embmean", aux={"emb": cos32},
                                    pair=pair)
    assert big != ranking.simulate(order, dies, R, T, tie=cos32)
    D, listed, *_ = study(seed)
    Rs, Ts = ranking.small_set_scores(D.astype(np.float64), listed)
    small = ranking.simulate(order, dies, Rs, Ts, pair=pair)
    assert small == ref_guided_online(order, dk, Rs, Ts, rank_mode="pair+max", pair=pair)


def test_pair_prior_control_permuted_obverses_cost_more():
    """The control of B115: obverse dies permuted across the coins keep the sets' sizes and lose the die pairing.
    With one obverse die per reverse die and no wrong label, the true pairing can only save decisions; it must save
    some, and more than the permuted labels."""
    gain, gain_perm = 0, 0
    for seed in range(6):
        R, T, cos32, order, dies = plateau_study(seed)
        pair = obverse_dies(order, dies, seed, share=1.0, known=1.0, n_obv=None)
        perm = list(np.array(pair, dtype=object)[np.random.default_rng(seed).permutation(len(pair))])
        base = ranking.simulate(order, dies, R, T, tie=cos32)["decisions"]
        gain += base - ranking.simulate(order, dies, R, T, tie=cos32, pair=pair)["decisions"]
        gain_perm += base - ranking.simulate(order, dies, R, T, tie=cos32, pair=perm)["decisions"]
    assert gain > 0 and gain > gain_perm
