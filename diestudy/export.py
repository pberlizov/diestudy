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

from . import batch, prep, style

NMO = Namespace("http://nomisma.org/ontology#")
CRM = Namespace("http://www.cidoc-crm.org/cidoc-crm/")
VOID = Namespace("http://rdfs.org/ns/void#")
DCT = Namespace("http://purl.org/dc/terms/")


def die_table(coins):
    """coins: DataFrame with coin, side, die and optional source, url, p_min and p_best (weakest and strongest link to
    another coin of its die)."""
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
            pbest = getattr(r, "p_best", float("nan"))
            weak = pd.notna(pbest) and pbest < 0.7
            note = "" if pd.isna(pbest) else "<br>link %.2f" % pbest
            cells.append('<figure class="%s"><img class="coin" src="%s" alt="%s"><figcaption>%s%s</figcaption></figure>' % (
                "weak" if weak else "", name, html.escape(str(r.coin)), html.escape(str(r.coin))[-28:], note))
        typ, _, code = str(die).rpartition(" ")
        rows.append('<section><h3>%s%s die %s <span class="mute">%d coin%s</span></h3><div class="plate">%s</div></section>' % (
            html.escape(typ) + ", " if typ else "",
            ("obverse" if side == "obv" else "reverse") if typ else ("Obverse" if side == "obv" else "Reverse"),
            html.escape(code), k, "" if k == 1 else "s", "".join(cells)))
    fonts = style.copy_fonts(out_dir)
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
            'initial-scale=1"><title>%s</title><style>%s%s'
            'main{max-width:1180px;margin:0 auto;padding:40px 28px 64px}section{margin-top:30px}h3 span{font-weight:400}'
            '.plate{grid-template-columns:repeat(auto-fill,minmax(%dpx,1fr))}'
            '@media print{:root{--paper:#fff}main{padding:0}section{break-inside:avoid}.legend{display:none}}'
            '</style></head><body><main><h1>%s</h1><p class="mute legend">Each coin shows its best link to another '
            'coin of its die. A red outline marks a link below 0.7.</p>%s</main></body></html>') % (
                html.escape(title), style.font_faces(fonts), style.css(), max(80, thumb // 2), html.escape(title),
                "".join(rows))
    path = os.path.join(out_dir, "plates.html")
    open(path, "w", encoding="utf-8").write(page)
    return path
