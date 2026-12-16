"""Placing coins into dies in ranked order: the review the study's decision counts measure.

Coins are placed one at a time. For each coin the dies found so far are ranked, and the reviewer is asked about them
in that order ("same die as this one?") until the answer is yes, or the next die's stop score falls below the cut,
in which case the coin starts a new die (or the reviewer searches on). The first question is always asked.

Scores for a type and side of N sides (indices 0..N-1):
  D       link probability on the pairs pass 1 scored (the listed pairs), 0 elsewhere
  listed  which pairs pass 1 scored
  C       the coarse screen (diestudy.candidates.coarse_scores) of every pair, -1..1

In a set small enough to score every pair (250 sides or fewer), the rank and stop scores are both top3(D): each
pair's score averaged with the mean of its three best paths through a third coin, min(D_ik, D_kj), so a candidate
die-mate is also judged by the coins both resemble. In a larger set pass 1 scores only each side's shortlist, and a
die-mate outside it scores 0. Three additions recover most of those misses:
  completion   every pair's rank score raised to the best path through one third coin, max_k min(D_ik, D_kj),
               with ranks tiered so listed and completed pairs come before the rest, which follow the coarse screen
  picks        each side's K nearest unlisted sides by the die embedding (diestudy.embed), scored by pass 1
  values       the picks' scores put on D's scale without labels: the network's hmax and the embedding's cosine,
               each mapped by an isotonic fit on the listed pairs against D. The stop score is the hmax value; the
               rank score the larger of the two (rule xhstop_maxrank).
Each step was tested on held-out die studies, against a target fixed in advance, before it was adopted.

Dies are ranked by their best member's rank score. In a large set the score also gains the coin's mean embedding
cosine to the die's members (the soft term: 9.0 % fewer decisions on the archive's whole coinages), and dies still
equal are ordered by that mean and then by age (the die's first coin).

When the reviewer places a coin's obverse before its reverse, the reverse dies already placed with that obverse die
come first in the reverse's ranking, each part in rank order (the die-pair prior: 12.7 % fewer decisions on the
archive's whole coinages. On Corpus Nummorum silver it needed 0.8454 times the decisions without it, short of the
target of 0.7929 set before that test).

Rule top3_diffused (small sets, opt-in until its fresh test reads): the rank score is top3 diffused over the set
(diffuse: each side keeps its 5 strongest top3 links, and a coin also scores high against coins it reaches through
chains of strong links), a die's rank score is the mean over its members, and the stop score stays top3. With both
sides of a coin in the run, the side whose top die scores higher is placed first and the other side takes the
die-pair prior from it (simulate_joint). On 44 small sets of five collections never used in training (Juillac,
Alexander museum and plates, Nero, the Ashmolean): 5,913 decisions against plain image matching's 6,998 (0.845 x) and
top3's 7,295 (1.042 x); one side at a time, without the joint order, 6,773. Those sets had been used before the rule
was chosen. The rule stays opt-in until it is measured on fresh sets.
"""
from collections import defaultdict

import numpy as np

CUT = 0.5
SMALL_SET = 250  # largest set (sides of one type and side) whose every pair pass 1 scores
SOFT = 1.0  # weight of the mean embedding cosine in a large set's rank score
DIFFUSE_K = 5  # strongest links each side keeps in diffuse()
DIFFUSE_ALPHA = 0.8  # weight of the paths through other coins in diffuse()
SCORE = {"top3_diffused": "mean"}  # a die's rank score under each rule: the mean over its members (others: the best)


def die_score(rule):
    """Placer's score for a rule: "mean" under top3_diffused, "max" (the best member) under every other rule."""
    return SCORE.get(rule, "max")


def maxmin(D, chunk=8):
    """M[i, j] = max over k of min(D[i, k], D[k, j]), with a zero diagonal. D is symmetric with a zero diagonal.
    min and max are exact in floating point, so the torch and numpy paths give identical results."""
    D = np.asarray(D, np.float32)
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        X = torch.from_numpy(np.ascontiguousarray(D))
        M = torch.zeros_like(X)
        for i0 in range(0, X.shape[0], chunk):
            M[i0:i0 + chunk] = torch.minimum(X[i0:i0 + chunk, :, None], X[None]).amax(dim=1)
        M.fill_diagonal_(0)
        return M.numpy()
    M = np.zeros_like(D)
    for i0 in range(0, D.shape[0], chunk):
        M[i0:i0 + chunk] = np.minimum(D[i0:i0 + chunk, :, None], D[None]).max(axis=1)
    np.fill_diagonal(M, 0)
    return M


def tiered(L, listed, C):
    """Rank scores in two tiers: a listed (or completed) score above the lowest listed score counts 2 + it; every
    other pair counts (coarse + 1) / 2, so it ranks below every listed pair and in the coarse screen's order."""
    lo = L[listed].min() if listed.any() else 0.0
    return np.where(L > lo, 2.0 + L, (C + 1.0) / 2.0)


def completed(Drank, Lrank, C):
    """Rank scores after completion through third coins, tiered (the rank of every large-set rule)."""
    M = np.maximum(Drank, maxmin(Drank))
    return tiered(M, Lrank | (M > 0), C)


def picks(cos, listed, k=20):
    """Each side's k nearest sides by cosine among the pairs pass 1 did not score, made symmetric (a pair is a pick
    if either side picks the other)."""
    N = len(cos)
    U = ~np.asarray(listed, bool)
    np.fill_diagonal(U, False)
    rank = np.argsort(-np.where(U, cos, -np.inf), axis=1, kind="stable")
    E = np.zeros((N, N), bool)
    E[np.repeat(np.arange(N), k), rank[:, :k].ravel()] = True
    E &= U
    return E | E.T


def _iso(x, y):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds="clip", increasing=True).fit(x, y)


def pick_values(D, listed, cos, E, hmax_listed, hmax_picks):
    """(p_xh, p_c) on the picks (np.nonzero(np.triu(E, 1)) order), each on D's scale without labels.
    hmax_listed, hmax_picks: N x N matrices of the network's best logit over pass 1's hypotheses, NaN where pass 1 did
    not score the pair. p_xh maps the picks' hmax by an isotonic fit of D on the listed pairs' hmax (a pick pass 1
    could not score gets the lowest value); p_c maps the cosine by an isotonic fit of D on the listed pairs' cosine."""
    ia, ib = np.nonzero(np.triu(listed, 1))
    ea, eb = np.nonzero(np.triu(E, 1))
    p_c = _iso(cos[ia, ib], D[ia, ib]).predict(cos[ea, eb]).astype(np.float32)
    LH = hmax_listed[ia, ib]
    ok = ~np.isnan(LH)
    p_xh = _iso(LH[ok], D[ia, ib][ok]).predict(np.nan_to_num(hmax_picks[ea, eb], nan=-99)).astype(np.float32)
    return p_xh, p_c


def large_set_scores(D, listed, C, cos, E, p_xh, p_c):
    """Rank and stop matrices under rule xhstop_maxrank: stop on p_xh, rank on max(p_xh, p_c), completed and
    tiered. Returns (R, T)."""
    ea, eb = np.nonzero(np.triu(E, 1))
    Ds, Dr = D.copy(), D.copy()
    Ds[ea, eb] = Ds[eb, ea] = p_xh
    r = np.maximum(p_xh, p_c)
    Dr[ea, eb] = Dr[eb, ea] = r
    return completed(Dr, listed | E, C), Ds


def shortlist_scores(D, listed, C):
    """Rank and stop matrices of a large set from pass 1's shortlist alone (no picks): completed and tiered rank,
    stop on D. Returns (R, T)."""
    return completed(D, listed, C), D


def top3(M):
    """(M + mean of the three largest min(M_ik, M_kj) over k) / 2, for a symmetric M with a zero diagonal."""
    n = len(M)
    t3 = np.zeros_like(M)
    k = min(3, n)
    for i in range(n):
        m = np.minimum(M[i][:, None], M)  # m[k, j] = min(M_ik, M_kj)
        t3[i] = np.partition(m, n - k, axis=0)[n - k:].mean(axis=0)
    return (M + t3) / 2


def small_set_scores(D, listed, diffused=False):
    """Rank and stop matrices of a set where pass 1 scored every pair (250 sides or fewer): both top3 of D on the
    scored pairs, 0 on any pair pass 1 did not score. With diffused (rule top3_diffused) the rank matrix is
    diffuse(top3) and the stop matrix stays top3. Returns (R, T)."""
    listed = listed | listed.T
    M = np.where(listed, np.maximum(D, D.T), 0.0).astype(np.float64)
    np.fill_diagonal(M, 0.0)
    R = np.where(listed, top3(M), 0.0)
    np.fill_diagonal(R, 0.0)
    return (diffuse(R), R) if diffused else (R, R)


def diffuse(M, k=DIFFUSE_K, alpha=DIFFUSE_ALPHA):
    """Manifold ranking (Zhou et al. 2004) on one side's score matrix M (symmetric, zero diagonal): each side keeps
    its k strongest links (the union made symmetric), the graph is normalised to S = D^-1/2 W D^-1/2 with D its
    degrees, and the scores are (I - alpha S)^-1 with the diagonal set to 0. A coin then also scores high against
    the coins it reaches through chains of strong links."""
    n = M.shape[0]
    W = np.clip(np.nan_to_num(np.asarray(M, np.float64), nan=0.0), 0.0, None)
    np.fill_diagonal(W, 0.0)
    if k < n - 1:
        idx = np.argpartition(-W, k, axis=1)[:, :k]
        K = np.zeros_like(W)
        r = np.arange(n)[:, None]
        K[r, idx] = W[r, idx]
        W = np.maximum(K, K.T)
    d = W.sum(axis=1)
    d[d <= 0] = 1.0
    S = W / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]
    F = np.linalg.inv(np.eye(n) - alpha * S)
    np.fill_diagonal(F, 0.0)
    return F


class Placer:
    """The review's state: dies found so far, in order of first appearance. candidates() ranks them for a coin;
    place() records the reviewer's answer.

    tie (optional, N x N, the embedding cosine): a die's rank score becomes its best member's plus soft x the coin's
    mean tie value over its members, and dies still equal are ordered by that mean, then by age. soft defaults to
    SOFT with a tie matrix and 0 without one.
    pair (optional, one entry per side): the die of the coin's other side as the reviewer placed it, or None. For a
    coin with an entry, the dies already placed with coins of that other-side die come first, each part in rank
    order (the die-pair prior).
    score: "max", a die's rank score is its best member's (every rule but top3_diffused); "mean", the mean over its
    members (rule top3_diffused; die_score() gives a rule's)."""

    def __init__(self, R, T, cut=CUT, tie=None, soft=None, pair=None, score="max"):
        self.R, self.T, self.cut, self.tie = R, T, cut, tie
        self.soft = (SOFT if tie is not None else 0.0) if soft is None else float(soft)
        if self.soft and tie is None:
            raise ValueError("soft needs a tie matrix")
        if score not in ("max", "mean"):
            raise ValueError("score is max or mean")
        if score == "mean" and self.soft:
            raise ValueError("the mean die score was measured without the soft term")
        self.pair, self.score = pair, score
        self.members, self.first, self.placed = defaultdict(list), {}, 0
        self.seen_with = defaultdict(set)  # other-side die -> this side's dies placed with it

    def candidates(self, i, prior=True):
        """Dies ranked for coin i: list of (die, rank score, stop score, asked). 'asked' marks the dies the review
        asks about before it proposes a new die: the first always, then while the stop score is at least the cut.
        prior=False ranks without the die-pair prior (the side of a coin placed first in simulate_joint)."""
        if not self.members:
            return []
        ks = list(self.members)
        if self.score == "mean":
            r = np.array([self.R[i, self.members[k]].mean() for k in ks])
        elif self.soft:
            row, Ri = self.tie[i], self.R[i]
            r = np.empty(len(ks))
            for j, k in enumerate(ks):
                m = self.members[k]
                r[j] = Ri[m].max() + self.soft * row[m].mean()  # dtypes as in the measured reference
        else:
            r = np.array([self.R[i, self.members[k]].max() for k in ks])
        s = np.array([self.T[i, self.members[k]].max() for k in ks])
        key = np.zeros(len(ks))
        if self.tie is not None:
            row = self.tie[i]
            for j, k in enumerate(ks):
                key[j] = row[self.members[k]].mean()
        o = sorted(range(len(ks)), key=lambda x: (-r[x], -key[x], self.first[ks[x]]))
        other = None if self.pair is None or not prior else self.pair[i]
        if other is not None and self.seen_with.get(other):
            P = self.seen_with[other]
            o = [x for x in o if ks[x] in P] + [x for x in o if ks[x] not in P]
        out, asking = [], True
        for n, x in enumerate(o):
            if n >= 1 and s[x] < self.cut:
                asking = False
            out.append((ks[x], float(r[x]), float(s[x]), asking))
        return out

    def place(self, i, die):
        if die not in self.first:
            self.first[die] = self.placed
        self.members[die].append(i)
        self.placed += 1
        if self.pair is not None and self.pair[i] is not None:
            self.seen_with[self.pair[i]].add(die)


def _charge(out, cands, d, members):
    """Add one coin's questions to out: the asked dies up to and including its own; a coin whose die was not asked
    (a miss) costs the rank of its die in the full list."""
    if cands:
        asked = [c[0] for c in cands if c[3]]
        if d in asked:
            out["decisions"] += asked.index(d) + 1
        else:
            out["decisions"] += len(asked)
            if d in members:
                extra = [c[0] for c in cands].index(d) + 1 - len(asked)
                out["decisions"] += extra
                out["misses"] += 1
                out["miss_cost"] += len(asked) + extra


def simulate(order, dies, R, T, cut=CUT, tie=None, soft=None, pair=None, score="max"):
    """Questions a reviewer answers to place every coin, given the true dies: for each coin, the asked dies up to
    and including its own; a coin whose die was not asked (a miss) costs the rank of its die in the full list.
    tie, soft, pair and score: Placer's. Returns {"decisions", "misses", "miss_cost"}."""
    p = Placer(R, T, cut, tie, soft, pair, score)
    out = {"decisions": 0, "misses": 0, "miss_cost": 0}
    for i, d in zip(order, dies):
        _charge(out, p.candidates(i), d, p.members)
        p.place(i, d)
    return out


def simulate_joint(obv, rev, cut=CUT, score="max"):
    """Questions to place a coinage's two sides coin by coin (the joint two-sided placement). obv and rev: dicts of
    R and T (the side's matrices), coins (each side's coin) and dies (each side's true die), indexed alike. Coins come
    in coin order. For a coin with both sides, the side whose top die has the higher rank score is placed first (no
    die yet counts as highest; ties: the obverse), ranked without the die-pair prior; the other side is then ranked
    with the prior from the first side's die. A side whose coin lacks the other side is placed alone, as the separate
    placements place it. Returns ({"decisions", "misses", "miss_cost"} of the obverse, the same of the reverse)."""
    S = []
    for me, other in ((obv, rev), (rev, obv)):
        die_of = dict(zip(other["coins"], other["dies"]))
        pair = [die_of.get(c) for c in me["coins"]]
        order = sorted(range(len(me["coins"])), key=lambda i: me["coins"][i])
        S.append({"p": Placer(me["R"], me["T"], cut, pair=pair, score=score), "dies": me["dies"],
                  "coins": me["coins"], "order": order, "at": 0,
                  "out": {"decisions": 0, "misses": 0, "miss_cost": 0}})

    def place(z, i, prior):
        _charge(z["out"], z["p"].candidates(i, prior), z["dies"][i], z["p"].members)
        z["p"].place(i, z["dies"][i])
        z["at"] += 1

    def lead(z, i):
        c = z["p"].candidates(i, prior=False)
        return c[0][1] if c else np.inf

    a, b = S
    while a["at"] < len(a["order"]) or b["at"] < len(b["order"]):
        ia = a["order"][a["at"]] if a["at"] < len(a["order"]) else None
        ib = b["order"][b["at"]] if b["at"] < len(b["order"]) else None
        if ia is not None and ib is not None and a["coins"][ia] == b["coins"][ib]:
            first, second = ((a, ia), (b, ib)) if lead(a, ia) >= lead(b, ib) else ((b, ib), (a, ia))
            place(*first, False)
            place(*second, True)
        elif ib is None or (ia is not None and a["coins"][ia] < b["coins"][ib]):
            place(a, ia, False)
        else:
            place(b, ib, True)  # as the separate placement places a reverse (no prior without its obverse's die)
    return a["out"], b["out"]
