"""Exports: die tables for publication, Nomisma linked data in the RRDP die model, and die plates.

The Nomisma export follows the Roman Republican Die Project pattern: each coin side points to a die URI through
nmo:hasDie / rdf:value, with an attribution (crm:E13_Attribute_Assignment) naming who made it, and the coin is
placed in a dataset with void:inDataset. Machine attributions are labelled as such, and reviewed ones carry the
reviewer, so a reader can tell the two apart.
"""
import html
import os

import cv2
import pandas as pd
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from . import batch, prep

NMO = Namespace("http://nomisma.org/ontology#")
CRM = Namespace("http://www.cidoc-crm.org/cidoc-crm/")
VOID = Namespace("http://rdfs.org/ns/void#")
DCT = Namespace("http://purl.org/dc/terms/")


def die_table(coins):
    """coins: DataFrame with coin, side, die and optional source, url, p_min (weakest link inside its die)."""
    t = coins.copy()
    t["coins_on_die"] = t.groupby(["side", "die"]).coin.transform("count")
    return t.sort_values(["side", "die", "coin"])


def workbook(path, coins, estimates, quality=None, pairs=None):
    """One Excel file for the study: dies, estimates, image quality, and the reviewed or doubtful pairs."""
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        die_table(coins).drop(columns=[c for c in ("key",) if c in coins], errors="ignore").to_excel(
            xw, sheet_name="dies", index=False)
        summary = coins.groupby(["type", "side", "die"]).coin.count().rename("coins").reset_index()
        summary.to_excel(xw, sheet_name="die list", index=False)
        estimates.to_excel(xw, sheet_name="estimates", index=False)
        if quality is not None:
            quality.to_excel(xw, sheet_name="image quality", index=False)
        if pairs is not None and len(pairs):
            cols = [c for c in ("key_a", "key_b", "type", "side", "p", "p_final", "g_inliers", "hp_ncc", "ssim_dist", "align")
                    if c in pairs]
            doubtful = pairs[(pairs.p_final > 0.05) & (pairs.p_final < 0.95)][cols]
            doubtful.sort_values("p_final", ascending=False).head(5000).to_excel(xw, sheet_name="doubtful pairs", index=False)
    return path


def nomisma_turtle(coins, die_base, dataset_uri, editor_uri=None, method_label="diestudy automatic attribution"):
    """coins: DataFrame with coin (URI or id), side ('obv'/'rev'), die (local id), reviewed (bool, optional)."""
    g = Graph()
    g.bind("nmo", NMO)
    g.bind("crm", CRM)
    g.bind("void", VOID)
    g.bind("dcterms", DCT)
    from urllib.parse import quote
    for r in coins.itertuples(index=False):
        if str(r.coin).startswith(("http://", "https://")):
            coin = URIRef(quote(str(r.coin), safe=":/?#[]@!$&'()*+,;=%-._~"))
        else:
            coin = URIRef(dataset_uri.rstrip("/") + "/coin/" + quote(str(r.coin), safe=""))
        side_node, die_node, attr = BNode(), BNode(), BNode()
        g.add((coin, RDF.type, NMO.NumismaticObject))
        g.add((coin, NMO.hasObverse if r.side == "obv" else NMO.hasReverse, side_node))
        g.add((side_node, NMO.hasDie, die_node))
        g.add((die_node, RDF.value, URIRef(die_base.rstrip("/") + "/" + quote(str(r.die), safe=""))))
        g.add((die_node, CRM.P141i_was_assigned_by, attr))
        g.add((attr, RDF.type, CRM.E13_Attribute_Assignment))
        if getattr(r, "reviewed", False) and editor_uri:
            g.add((attr, CRM.P14_carried_out_by, URIRef(editor_uri)))
        else:
            g.add((attr, DCT.description, Literal(method_label)))
        if hasattr(r, "p_min") and pd.notna(r.p_min):
            g.add((attr, DCT.description, Literal("weakest link probability %.3f" % r.p_min, datatype=XSD.string)))
        g.add((coin, VOID.inDataset, URIRef(dataset_uri)))
    return g.serialize(format="turtle")


def plates(coins, key_of, cache_dir, out_dir, title, thumb=200):
    """One HTML page with a row of thumbnails per die (largest dies first), for checking and for publication."""
    os.makedirs(os.path.join(out_dir, "plates"), exist_ok=True)
    rows = []
    order = coins.groupby(["side", "die"]).coin.count().sort_values(ascending=False)
    for (side, die), k in order.items():
        cells = []
        for r in coins[(coins.side == side) & (coins.die == die)].itertuples(index=False):
            key = key_of.get((r.coin, side))
            if key is None:
                continue
            P, _ = batch.load(cache_dir, key)
            name = "plates/%s.jpg" % key
            prep.save_image(os.path.join(out_dir, name), cv2.resize(P.image, (thumb, thumb), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            pmin = getattr(r, "p_min", float("nan"))
            weak = pd.notna(pmin) and pmin < 0.7
            note = "" if pd.isna(pmin) else " &middot; weakest link %.2f" % pmin
            cells.append('<figure class="%s"><img src="%s" alt=""><figcaption>%s%s</figcaption></figure>' % (
                "weak" if weak else "", name, html.escape(str(r.coin))[-28:], note))
        rows.append('<section><h2>%s die %s <span>%d coin%s</span></h2><div class="row">%s</div></section>' % (
            "Obverse" if side == "obv" else "Reverse", html.escape(str(die)), k, "" if k == 1 else "s", "".join(cells)))
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
            'initial-scale=1"><title>Die plates</title><style>body{font:14px system-ui,sans-serif;margin:16px;background:#fafaf7;'
            'color:#1d1d1b}@media (prefers-color-scheme: dark){body{background:#161616;color:#eee}}h1{font-size:18px}'
            'h2{font-size:15px;margin:18px 0 6px}h2 span{font-weight:normal;color:#888}.row{display:flex;flex-wrap:wrap;gap:8px}'
            'figure{margin:0;width:%dpx}img{width:100%%;border-radius:50%%}figcaption{font-size:11px;color:#888;'
            'overflow-wrap:anywhere}figure.weak img{outline:3px solid #c62828;outline-offset:2px}'
            '@media print{body{background:#fff;color:#000;margin:0}section{break-inside:avoid}p{display:none}}'
            '</style></head><body><h1>%s</h1><p style="color:#888">A red ring marks a coin held in its die by a '
            'link below 0.7: check it first.</p>%s</body></html>') % (thumb, html.escape(title), "".join(rows))
    path = os.path.join(out_dir, "plates.html")
    open(path, "w", encoding="utf-8").write(page)
    return path
