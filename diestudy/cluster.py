"""Grouping coin sides into dies, with conflict reports and reviewer constraints.

Input is a set of scored pairs: either a link probability p (calibrated) or a distance d (lower = more alike).
Clustering is agglomerative on a precomputed distance matrix; unscored pairs count as far apart.
Reviewer decisions override the model: a confirmed link sets the distance to 0, a rejected one to the maximum,
and a rejected pair is never merged (cannot-link is enforced after clustering by splitting).
"""
from collections import defaultdict

import networkx as nx
import numpy as np
from sklearn.cluster import AgglomerativeClustering


def distance_matrix(ids, pairs, values, far=1.0):
    pos = {k: i for i, k in enumerate(ids)}
    D = np.full((len(ids), len(ids)), far, np.float64)
    np.fill_diagonal(D, 0.0)
    for (a, b), v in zip(pairs, values):
        if a in pos and b in pos:
            i, j = pos[a], pos[b]
            D[i, j] = D[j, i] = min(D[i, j], v)
    return D


def agglomerative(ids, pairs, dists, threshold, linkage="single", far=None):
    ids = list(ids)
    if len(ids) == 1:
        return {ids[0]: 0}
    far = far if far is not None else max(1.0, float(np.max(dists)) * 2 if len(dists) else 1.0)
    D = distance_matrix(ids, pairs, dists, far=far)
    model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=linkage,
                                    distance_threshold=threshold)
    lab = model.fit_predict(D)
    return {k: int(l) for k, l in zip(ids, lab)}


def merge_must_link(labels, must):
    """Merge the clusters joined by confirmed links: a reviewer who says two coins share a die says their two dies
    are one."""
    parent = {l: l for l in set(labels.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in must:
        if a in labels and b in labels:
            ra, rb = find(labels[a]), find(labels[b])
            if ra != rb:
                parent[rb] = ra
    return {k: find(l) for k, l in labels.items()}


def form(ids, pairs, probs, decisions, threshold, linkage="average"):
    """Dies under reviewer decisions (or known labels). Pairs decided 'different' are set far apart before
    clustering and never end in one die; pairs decided 'same' merge their two clusters after clustering. Setting a
    confirmed pair's distance to zero instead would pull its two coins out of their dies under average linkage and
    split them. decisions: {(a, b): 'same' | 'different' | 'unsure'} in either order."""
    dec = {frozenset(k): v for k, v in decisions.items()}
    p = [0.0 if dec.get(frozenset(x)) == "different" else float(v) for x, v in zip(pairs, probs)]
    dist = [1 - v for v in p]
    lab = agglomerative(ids, pairs, dist, 1 - threshold, linkage=linkage, far=1.0)
    lab = merge_must_link(lab, [tuple(k) for k, v in dec.items() if v == "same" and len(k) == 2])
    strong = [0.0 if dec.get(frozenset(x)) == "same" else d for x, d in zip(pairs, dist)]
    return enforce_cannot_link(lab, {k for k, v in dec.items() if v == "different"}, pairs, strong)


def within_pairs(labels):
    """Number of coin pairs that share a die under a labelling."""
    from collections import Counter
    return sum(c * (c - 1) // 2 for c in Counter(labels.values()).values())


CUT_GRID = tuple(round(float(x), 3) for x in np.linspace(0.02, 0.9, 45))


def expected_cut(ids, pairs, probs, decisions=None, linkage="average", grid=CUT_GRID):
    """Dies for a study without labels. Calibrated probabilities sum to the expected number of die links among the
    scored pairs; the cut (probability threshold) is chosen so that the number of within-die pairs comes closest
    to that sum. A fixed cut taken from other studies over-splits a study whose links score low and over-merges one
    whose false pairs score high. Returns (labels, threshold, expected links, within-die pairs)."""
    expected = float(np.sum(probs))
    best = None
    for t in grid:
        lab = form(ids, pairs, probs, decisions or {}, t, linkage)
        within = within_pairs(lab)
        gap = abs(within - expected)
        if best is None or gap < best[0]:
            best = (gap, lab, t, within)
    return best[1], best[2], expected, best[3]


def apply_decisions(pairs, dists, decisions, d_link=0.0, d_reject=None):
    """decisions: dict {(a, b): 'same' | 'different'}; returns adjusted distances and the cannot-link set."""
    d_reject = d_reject if d_reject is not None else max(dists) * 10 + 10 if len(dists) else 10.0
    out = []
    cannot = set()
    for (a, b), d in zip(pairs, dists):
        dec = decisions.get((a, b)) or decisions.get((b, a))
        if dec == "same":
            out.append(d_link)
        elif dec == "different":
            out.append(d_reject)
            cannot.add(frozenset((a, b)))
        else:
            out.append(d)
    for (a, b), dec in decisions.items():
        if dec == "different":
            cannot.add(frozenset((a, b)))
    return out, cannot


def enforce_cannot_link(labels, cannot, pairs, dists):
    """Split any cluster that contains a rejected pair: rebuild it from its strongest internal links (max spanning
    forest) and cut the weakest edge on the path between the rejected pair until they separate."""
    if not cannot:
        return labels
    w = {}
    for (a, b), d in zip(pairs, dists):
        w[frozenset((a, b))] = -d
    members = defaultdict(list)
    for k, l in labels.items():
        members[l].append(k)
    out = dict(labels)
    nxt = max(labels.values()) + 1 if labels else 0
    for l, ks in members.items():
        bad = [c for c in cannot if c <= set(ks)]
        if not bad:
            continue
        G = nx.Graph()
        G.add_nodes_from(ks)
        for e, wt in w.items():
            if e <= set(ks) and frozenset(e) not in cannot:
                a, b = tuple(e)
                G.add_edge(a, b, weight=wt)
        T = nx.maximum_spanning_tree(G)
        for c in bad:
            a, b = tuple(c)
            while nx.has_path(T, a, b):
                path = nx.shortest_path(T, a, b)
                edges = list(zip(path[:-1], path[1:]))
                weakest = min(edges, key=lambda e: T.edges[e]["weight"])
                T.remove_edge(*weakest)
        for comp in nx.connected_components(T):
            for k in comp:
                out[k] = nxt
            nxt += 1
    return out


def conflicts(labels, pairs, probs, hi=0.9, lo=0.1):
    """Triangles that break transitivity: a~b and b~c strongly but a vs c strongly apart. For review."""
    p = {}
    for (a, b), v in zip(pairs, probs):
        if a != b:  # a pairs.csv from an older run can hold an image paired with itself
            p[frozenset((a, b))] = v
    strong = defaultdict(set)
    for e, v in p.items():
        if v >= hi:
            a, b = tuple(e)
            strong[a].add(b)
            strong[b].add(a)
    out = []
    for b, nb in strong.items():
        nb = sorted(nb)
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                v = p.get(frozenset((nb[i], nb[j])))
                if v is not None and v <= lo:
                    out.append((nb[i], b, nb[j], v))
    return out
