"""The measured review's scores for one run: per type and side, the rank and stop matrices of diestudy.ranking.

A set of at most 250 sides has every pair scored and uses top3 of the link probabilities. A larger set has pass 1's
shortlist (each side's 80 best partners by the coarse screen); with the die embedding and the networks it also gets
each side's 20 nearest unlisted sides by the embedding (picks), scored by pass 1 and the networks, whose values are
put on the probabilities' scale without labels (rule xhstop_maxrank). Without them it uses the shortlist alone,
completed through third coins.

plan() runs before scoring and names the pick pairs to score; scores() runs after and returns (R, T); save() and
load() keep them beside the run (OUT/placement/) for the review server.
"""
import os

import numpy as np

from . import ranking

PICKS = 20


def _matrix(n, ia, ib, v, fill=0.0, dtype=np.float64):
    M = np.full((n, n), fill, dtype)
    M[ia, ib] = v
    M[ib, ia] = v
    return M


def plan(keys, listed_pairs, C=None, cache_dir=None, embed_model=None, k=None):
    """keys: the set's sides, sorted; listed_pairs: pass 1's pairs (a, b) with a < b; C: the coarse screen's matrix
    over keys (None when every pair is listed). With embed_model (diestudy.embed.load()) and C, picks k nearest
    unlisted sides per side. Returns a plan dict; plan["picks"] are the extra pairs to score."""
    pos = {k_: i for i, k_ in enumerate(keys)}
    n = len(keys)
    L = np.zeros((n, n), bool)
    if listed_pairs:
        ia = np.array([pos[a] for a, _ in listed_pairs])
        ib = np.array([pos[b] for _, b in listed_pairs])
        L[ia, ib] = L[ib, ia] = True
    p = {"keys": list(keys), "listed": L, "C": C, "cos": None, "E": None, "picks": []}
    if n > ranking.SMALL_SET and C is not None and embed_model is not None:
        from . import embed
        V = embed.side_vectors(keys, cache_dir, model=embed_model)
        cos = (V @ V.T).astype(np.float32)
        E = ranking.picks(cos, L, k=k or PICKS)
        ea, eb = np.nonzero(np.triu(E, 1))
        p.update(cos=cos, E=E, picks=[(keys[a], keys[b]) for a, b in zip(ea, eb)])
    return p


def tie_key(p, rule):
    """The matrix that orders dies tied on rank score (diestudy.ranking.Placer's tie): the embedding cosine under rule
    xhstop_maxrank, the only rule it was measured on; None (age order) otherwise."""
    return p["cos"] if rule == "xhstop_maxrank" else None


SMALL_RULES = ("top3", "top3_diffused")  # a small set's rules: top3 the default, top3_diffused opt-in (ranking.py)


def scores(p, pairs, small_rule="top3"):
    """(R, T, rule) for a planned set, from the scored pairs table (key_a, key_b, p and, with picks, hmax).
    small_rule: the rule of a set of 250 sides or fewer, top3 or top3_diffused (diestudy.ranking)."""
    if small_rule not in SMALL_RULES:
        raise ValueError("small_rule is one of %s" % ", ".join(SMALL_RULES))
    keys, L = p["keys"], p["listed"]
    n = len(keys)
    pos = {k: i for i, k in enumerate(keys)}
    a = np.array([pos.get(x, -1) for x in pairs.key_a], dtype=np.int64)  # int even when the set has no pairs
    b = np.array([pos.get(x, -1) for x in pairs.key_b], dtype=np.int64)
    ok = (a >= 0) & (b >= 0)
    a, b, sub = a[ok], b[ok], pairs[ok]
    listed = L[a, b]
    pv = np.clip(np.nan_to_num(sub.p.values[listed].astype(np.float64)), 0.0, 1.0)
    if n <= ranking.SMALL_SET or p["C"] is None:
        D = _matrix(n, a[listed], b[listed], pv)  # float64, as in the measurements
        np.fill_diagonal(D, 0.0)
        R, T = ranking.small_set_scores(D, L, diffused=small_rule == "top3_diffused")
        return R, T, small_rule
    D = _matrix(n, a[listed], b[listed], pv, dtype=np.float32)  # float32, as the large-set replays held them
    np.fill_diagonal(D, 0.0)
    if p["E"] is None:
        R, T = ranking.shortlist_scores(D, L, p["C"])
        return R, T, "shortlist"
    H = _matrix(n, a, b, sub.hmax.values.astype(np.float32), fill=np.nan, dtype=np.float32)
    p_xh, p_c = ranking.pick_values(D, L, p["cos"], p["E"], np.where(L, H, np.nan), H)
    R, T = ranking.large_set_scores(D, L, p["C"], p["cos"], p["E"], p_xh, p_c)
    return R, T, "xhstop_maxrank"


def _name(typ, side):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in "%s__%s" % (typ, side))


def save(out, typ, side, keys, R, T, rule, tie=None):
    folder = os.path.join(out, "placement")
    os.makedirs(folder, exist_ok=True)
    extra = {} if tie is None else {"tie": tie}
    np.savez_compressed(os.path.join(folder, _name(typ, side) + ".npz"), keys=np.array(keys), R=R, T=T,
                        rule=np.array(rule), type=np.array(str(typ)), side=np.array(str(side)), **extra)


def link_sides(obv, rev, coin_of):
    """Wire a coinage's two sessions for the joint two-sided placement (ranking.simulate_joint): each side's die-pair
    prior reads the dies the reviewer gave the other side of the same coins, the obverse's from the reverse as well
    as the reverse's from the obverse. coin_of: {key: coin} for both sides' keys. The side of a coin placed first has
    no prior (its other side has no die yet); the side placed second has it."""
    def dies_from(src, dst):
        key_of = {coin_of[k]: k for k in dst.keys if k in coin_of}
        return lambda: {key_of[coin_of[k]]: d for k, d in src.log if coin_of.get(k) in key_of}
    obv.other, rev.other = dies_from(rev, obv), dies_from(obv, rev)
    obv._rebuild()
    rev._rebuild()


def next_side(obv, rev, coin_of):
    """Which of a coinage's two sessions places next under the joint two-sided placement: for a coin whose sides both
    wait, the side whose top die has the higher rank score (Session.lead; no die yet counts highest; ties: the
    obverse); otherwise the side whose current coin comes first in coin order. Returns "obv", "rev" or None when both
    sides are placed."""
    ko, kr = obv.current(), rev.current()
    if ko is None or kr is None:
        return None if ko is None and kr is None else ("rev" if ko is None else "obv")
    co, cr = coin_of[ko], coin_of[kr]
    if co == cr:
        return "obv" if obv.lead() >= rev.lead() else "rev"
    return "obv" if co < cr else "rev"


def set_small_rule(out, rule):
    """Switch a scored run's small sets (rules top3 and top3_diffused) to rule, in place: top3_diffused's rank matrix
    is diffuse(top3) of the saved stop matrix, which is top3 under both rules, so no pair is scored again. Large sets
    are left as they are. A placement review already under way keeps its log; only the ranking of the coins still to
    place changes. Returns the (type, side) groups switched."""
    if rule not in SMALL_RULES:
        raise ValueError("rule is one of %s" % ", ".join(SMALL_RULES))
    done = []
    for (typ, side), (keys, _, T, old, tie) in load(out).items():
        if old in SMALL_RULES and old != rule:
            save(out, typ, side, keys, ranking.diffuse(T) if rule == "top3_diffused" else T, T, rule, tie)
            done.append((typ, side))
    return done


def load(out):
    """{(type, side): (keys, R, T, rule, tie)} of a run; tie is None where dies tied on rank score keep age order."""
    folder = os.path.join(out, "placement")
    res = {}
    if not os.path.isdir(folder):
        return res
    for f in sorted(os.listdir(folder)):
        if f.endswith(".npz"):
            z = np.load(os.path.join(folder, f), allow_pickle=False)
            res[(str(z["type"]), str(z["side"]))] = ([str(k) for k in z["keys"]], z["R"], z["T"], str(z["rule"]),
                                                     z["tie"] if "tie" in z.files else None)
    return res


class Session:
    """One reviewer placing the coins of one type and side, in order, into dies (diestudy.ranking.Placer).

    current() is the coin to place; candidates() its dies in rank order, 'asked' marking those the review asks about
    before it proposes a new die. place(die) records the answer (None: a new die); undo() takes the last one back.
    log holds (key, die) in order; replaying it restores a session. tie: diestudy.ranking.Placer's. other (optional,
    for a reverse set): a function giving {key: the die of the coin's obverse as the reviewer placed it}, asked again
    before each ranking, for the die-pair prior. rule: the scores' rule (placement.load's), which sets how a die's
    rank score is formed (ranking.die_score: the mean over its members under top3_diffused); setting it later
    re-ranks."""

    def __init__(self, keys, R, T, order, cut=ranking.CUT, tie=None, other=None, rule=None):
        self.keys, self.R, self.T, self.cut, self.tie, self.other = list(keys), R, T, cut, tie, other
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.base = [k for k in order if k in self.pos]  # every coin of the set, in review order
        self.order = list(self.base)  # the coins placed, in the order placed, then those still to place
        self.log = []
        self._rule = rule
        self._rebuild()

    @property
    def rule(self):
        return self._rule

    @rule.setter
    def rule(self, value):
        self._rule = value
        self._rebuild()

    def _pair_now(self):
        if self.other is None:
            return None
        got = self.other()
        return [got.get(k) for k in self.keys]

    def _rebuild(self):
        self.pair = self._pair_now()
        self.placer = ranking.Placer(self.R, self.T, self.cut, self.tie, pair=self.pair,
                                     score=ranking.die_score(self._rule))
        self.n_dies = 0
        for k, d in self.log:
            self.placer.place(self.pos[k], d)
            self.n_dies = max(self.n_dies, d + 1)

    def current(self):
        return self.order[len(self.log)] if len(self.log) < len(self.order) else None

    def candidates(self):
        """[{die, members, best, rank, stop, asked}] for the current coin; best is the member it resembles most."""
        k = self.current()
        if k is None:
            return []
        if self.other is not None and self._pair_now() != self.pair:
            self._rebuild()  # the obverse placements changed since the last ranking
        i = self.pos[k]
        out = []
        for d, r, s, asked in self.placer.candidates(i):
            ms = self.placer.members[d]
            best = ms[int(np.argmax(self.R[i, ms]))]
            out.append({"die": int(d), "members": [self.keys[m] for m in ms], "best": self.keys[best],
                        "rank": float(r), "stop": float(s), "asked": bool(asked)})
        return out

    def place(self, die=None):
        k = self.current()
        if k is None:
            raise KeyError("every coin is placed")
        if self.other is not None and self._pair_now() != self.pair:
            self._rebuild()
        if die is None:
            die = self.n_dies
        elif die not in self.placer.members:
            raise KeyError("no such die")
        self.log.append((k, int(die)))
        self.placer.place(self.pos[k], int(die))
        self.n_dies = max(self.n_dies, int(die) + 1)
        return k, int(die)

    def undo(self):
        if not self.log:
            return False
        self.log.pop()
        self._rebuild()
        return True

    def lead(self):
        """The current coin's top die's rank score without the die-pair prior (inf before any die): how sure the
        ranking is of this side, for next_side()."""
        k = self.current()
        if k is None:
            return None
        if self.other is not None and self._pair_now() != self.pair:
            self._rebuild()
        c = self.placer.candidates(self.pos[k], prior=False)
        return c[0][1] if c else float("inf")

    def drop(self, key):
        """Leave a coin not yet placed out of the order (marked unreadable)."""
        if key in self.order[len(self.log):]:
            self.order.remove(key)

    def readd(self, key):
        """Put a dropped coin back among the coins still to place, at its place in the review order."""
        if key in self.pos and key not in self.order:
            todo = set(self.order[len(self.log):]) | {key}
            self.order = self.order[:len(self.log)] + [k for k in self.base if k in todo]

    def restore(self, log):
        """Replay a saved log, up to the first entry naming a coin outside this set, a coin placed twice or a die not
        yet made. The coins placed come first in the order, in the order placed (a coin marked unreadable after its
        placement stays in its die); the others follow as before."""
        self.log, n, seen = [], 0, set()
        for k, d in log:
            if k not in self.pos or k in seen or not 0 <= int(d) <= n:
                break
            self.log.append((k, int(d)))
            seen.add(k)
            n = max(n, int(d) + 1)
        keep = set(self.order)
        self.order = [k for k, _ in self.log] + [k for k in self.base if k in keep and k not in seen]
        self._rebuild()
