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


def scores(p, pairs):
    """(R, T, rule) for a planned set, from the scored pairs table (key_a, key_b, p and, with picks, hmax)."""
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
        R, T = ranking.small_set_scores(D, L)
        return R, T, "top3"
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
    before each ranking, for the die-pair prior."""

    def __init__(self, keys, R, T, order, cut=ranking.CUT, tie=None, other=None):
        self.keys, self.R, self.T, self.cut, self.tie, self.other = list(keys), R, T, cut, tie, other
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.base = [k for k in order if k in self.pos]  # every coin of the set, in review order
        self.order = list(self.base)  # the coins placed, in the order placed, then those still to place
        self.log = []
        self._rebuild()

    def _pair_now(self):
        if self.other is None:
            return None
        got = self.other()
        return [got.get(k) for k in self.keys]

    def _rebuild(self):
        self.pair = self._pair_now()
        self.placer = ranking.Placer(self.R, self.T, self.cut, self.tie, pair=self.pair)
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
