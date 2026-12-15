"""Die-link charts: obverse dies on one row, reverse dies on the other, a line for each pairing seen on a coin.

Components are drawn separately, ordered by size; within a component the reverse dies are ordered by the mean
position of the obverses they pair with (one barycentric sweep each way), which removes most crossings.
Line width grows with the number of coins showing that pairing. Output is a standalone SVG.
"""
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

import networkx as nx


def link_graph(coins):
    """coins: iterable of (coin_id, obverse_die, reverse_die); either die may be None."""
    G = nx.Graph()
    w = Counter()
    for coin, o, r in coins:
        if o is not None:
            G.add_node(("o", o))
        if r is not None:
            G.add_node(("r", r))
        if o is not None and r is not None:
            w[(("o", o), ("r", r))] += 1
    for (a, b), k in w.items():
        G.add_edge(a, b, coins=k)
    return G


def _order(comp, G):
    obv = sorted([n for n in comp if n[0] == "o"], key=lambda n: str(n[1]))
    rev = sorted([n for n in comp if n[0] == "r"], key=lambda n: str(n[1]))
    for _ in range(3):
        pos = {n: i for i, n in enumerate(obv)}
        rev.sort(key=lambda n: sum(pos[m] for m in G[n]) / max(1, len(G[n])) if G[n] else 1e9)
        pos = {n: i for i, n in enumerate(rev)}
        obv.sort(key=lambda n: sum(pos[m] for m in G[n]) / max(1, len(G[n])) if G[n] else 1e9)
    return obv, rev


def svg(G, title="Die links", col=46, row=150, margin=40):
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    blocks, x = [], margin
    for comp in comps:
        obv, rev = _order(comp, G)
        width = max(len(obv), len(rev)) * col
        blocks.append((x, obv, rev))
        x += width + col
    W, H = max(x + margin, 300), row + 2 * margin + 60
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="sans-serif" font-size="11">' % (W, H, W, H),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="%d" y="22" font-size="15" font-weight="bold">%s</text>' % (margin, escape(title)),
           '<text x="%d" y="%d" fill="#555">obverse dies</text>' % (margin, margin + 22),
           '<text x="%d" y="%d" fill="#555">reverse dies</text>' % (margin, margin + 60 + row + 4)]
    y_o, y_r = margin + 40, margin + 40 + row
    for x0, obv, rev in blocks:
        px = {n: x0 + i * col + col / 2 for i, n in enumerate(obv)}
        px.update({n: x0 + i * col + col / 2 for i, n in enumerate(rev)})
        for a, b, d in G.edges(data=True):
            if a in px and b in px:
                o, r = (a, b) if a[0] == "o" else (b, a)
                out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#3a6ea5" stroke-width="%.1f" '
                           'stroke-opacity="0.75"><title>%s / %s: %d coin(s)</title></line>' % (
                               px[o], y_o, px[r], y_r, 1 + 1.5 * (d["coins"] - 1) ** 0.5,
                               escape(str(o[1])), escape(str(r[1])), d["coins"]))
        for n in obv:
            out.append('<circle cx="%.1f" cy="%d" r="9" fill="#f2c14e" stroke="#7a5c00"><title>obverse %s</title>'
                       '</circle><text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
                           px[n], y_o, escape(str(n[1])), px[n], y_o - 14, escape(str(n[1]))[-6:]))
        for n in rev:
            out.append('<rect x="%.1f" y="%d" width="18" height="18" fill="#9ccfd8" stroke="#2a6f7a"><title>reverse '
                       '%s</title></rect><text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
                           px[n] - 9, y_r - 9, escape(str(n[1])), px[n], y_r + 24, escape(str(n[1]))[-6:]))
    out.append("</svg>")
    return "\n".join(out)


def summary(G):
    comps = list(nx.connected_components(G))
    return {"obverse_dies": sum(1 for n in G if n[0] == "o"), "reverse_dies": sum(1 for n in G if n[0] == "r"),
            "pairings": G.number_of_edges(), "components": len(comps),
            "largest_component": max((len(c) for c in comps), default=0)}
