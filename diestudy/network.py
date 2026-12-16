"""Die-link charts: obverse dies on one row, reverse dies on the other, a line for each pairing seen on a coin.

Components are drawn separately, ordered by size; within a component the reverse dies are ordered by the mean
position of the obverses they pair with (one barycentric sweep each way), which removes most crossings.
Line width grows with the number of coins showing that pairing. Output is a standalone SVG.
"""
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

import networkx as nx

from . import style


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


def _short(die):
    """O54 for 'Maroneia distater O54': the type is in the chart's title."""
    return str(die).split()[-1]


def svg(G, title="Die links", col=46, row=150, margin=40, max_width=1100):
    """Obverse dies above, reverse dies below, one line per die pairing (thicker for more coins). Each linked group
    keeps its dies together; groups wrap into bands to stay within max_width."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    band = row + 80
    blocks, x, top = [], margin, 0
    for comp in comps:
        obv, rev = _order(comp, G)
        width = max(len(obv), len(rev)) * col
        if x > margin and x + width > max_width - margin:
            x, top = margin, top + band
        blocks.append((x, top, obv, rev))
        x += width + col
    right = max((x0 + max(len(o), len(r)) * col for x0, _, o, r in blocks), default=0)
    W = max(300, right + margin)
    H = top + 100 + row + margin
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="\'IBM Plex Sans\', system-ui, sans-serif" font-size="11" fill="%s">' % (W, H, W, H, style.INK),
           '<rect width="100%%" height="100%%" fill="%s"/>' % style.PAPER,
           '<text x="%d" y="28" font-size="16" font-weight="600">%s</text>' % (margin, escape(title)),
           '<rect x="%d" y="44" width="10" height="10" fill="%s"/><text x="%d" y="53" fill="%s">Obverse dies</text>' % (
               margin, style.OBVERSE, margin + 16, style.MUTE),
           '<rect x="%d" y="44" width="10" height="10" fill="%s"/><text x="%d" y="53" fill="%s">Reverse dies</text>' % (
               margin + 110, style.REVERSE, margin + 126, style.MUTE)]
    for x0, top, obv, rev in blocks:
        y_o, y_r = 100 + top, 100 + top + row
        px = {n: x0 + i * col + col / 2 for i, n in enumerate(obv)}
        px.update({n: x0 + i * col + col / 2 for i, n in enumerate(rev)})
        for a, b, d in G.edges(data=True):
            if a in px and b in px:
                o, r = (a, b) if a[0] == "o" else (b, a)
                out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="%.1f" '
                           'stroke-opacity="0.55"><title>%s and %s, %d coin%s</title></line>' % (
                               px[o], y_o, px[r], y_r, style.INK, 1 + 1.5 * (d["coins"] - 1) ** 0.5,
                               escape(_short(o[1])), escape(_short(r[1])), d["coins"], "" if d["coins"] == 1 else "s"))
        for n in obv:
            out.append('<rect x="%.1f" y="%d" width="14" height="14" fill="%s"><title>Obverse die %s</title></rect>'
                       '<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
                           px[n] - 7, y_o - 7, style.OBVERSE, escape(str(n[1])), px[n], y_o - 14,
                           escape(_short(n[1]))))
        for n in rev:
            out.append('<rect x="%.1f" y="%d" width="14" height="14" fill="%s"><title>Reverse die %s</title></rect>'
                       '<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
                           px[n] - 7, y_r - 7, style.REVERSE, escape(str(n[1])), px[n], y_r + 22,
                           escape(_short(n[1]))))
    out.append("</svg>")
    return "\n".join(out)


def summary(G):
    comps = list(nx.connected_components(G))
    return {"obverse_dies": sum(1 for n in G if n[0] == "o"), "reverse_dies": sum(1 for n in G if n[0] == "r"),
            "pairings": G.number_of_edges(), "components": len(comps),
            "largest_component": max((len(c) for c in comps), default=0)}
