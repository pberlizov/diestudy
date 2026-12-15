"""Building a manifest from open sources: Nomisma die links, IIIF manifests, and a polite downloader.

- nomisma_dies(): coin sides with die attributions and image URLs from the Nomisma SPARQL endpoint (the Roman
  Republican Die Project publishes there; any project using the same model can be read the same way).
- iiif_images(): canvases of a IIIF Presentation manifest (v2 or v3) with their image URLs and labels, sides
  guessed from labels such as 'obverse'/'reverse', 'Vs'/'Rs', 'avers'/'revers'.
- fetch(): resumable, rate-limited download with validation and an index of what arrived.
"""
import csv
import hashlib
import io
import os
import time
import urllib.parse

import requests

UA = {"User-Agent": "diestudy (die-study research tool)"}
SPARQL = "https://nomisma.org/query"
_QUERY = """PREFIX nmo: <http://nomisma.org/ontology#> PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX foaf: <http://xmlns.com/foaf/0.1/> PREFIX void: <http://rdfs.org/ns/void#>
SELECT ?coin ?die ?img WHERE {{
  GRAPH ?g {{ ?coin nmo:{side} ?s . ?s nmo:hasDie/rdf:value ?die . }}
  {filter}
  ?coin nmo:{side} ?os . ?os foaf:depiction ?img .
}} ORDER BY ?coin LIMIT {limit} OFFSET {offset}"""


def nomisma_dies(die_prefix=None, endpoint=SPARQL, page=10000, pause=2.0):
    """Yield dicts (coin, side, die, image_url). die_prefix limits to dies whose URI starts with it."""
    flt = 'FILTER(STRSTARTS(STR(?die), "%s"))' % die_prefix if die_prefix else ""
    for side, tag in (("hasObverse", "obv"), ("hasReverse", "rev")):
        off = 0
        while True:
            q = _QUERY.format(side=side, filter=flt, limit=page, offset=off)
            r = requests.get(endpoint, params={"query": q}, headers=dict(UA, Accept="application/sparql-results+json"),
                             timeout=600)
            r.raise_for_status()
            rows = r.json()["results"]["bindings"]
            for b in rows:
                yield {"coin": b["coin"]["value"], "side": tag, "die": b["die"]["value"], "image_url": b["img"]["value"]}
            if len(rows) < page:
                break
            off += page
            time.sleep(pause)


SIDE_WORDS = {"obv": ("obverse", "obv", "avers", "vs", "droit", "recto"), "rev": ("reverse", "rev", "revers", "rs", "verso")}


def _label(x):
    if isinstance(x, dict):  # IIIF v3 language map
        return " ".join(v for vals in x.values() for v in (vals if isinstance(vals, list) else [vals]))
    return str(x or "")


def guess_side(label):
    words = set("".join(c if c.isalnum() else " " for c in label.lower()).split())
    for side, keys in SIDE_WORDS.items():
        if words & set(keys):
            return side
    return ""


def iiif_images(manifest_url, width=1200):
    """Canvases of a IIIF manifest -> list of dicts (label, side, image_url)."""
    m = requests.get(manifest_url, headers=UA, timeout=60).json()
    out = []
    if "sequences" in m:  # v2
        for cv in m["sequences"][0].get("canvases", []):
            for im in cv.get("images", []):
                svc = im["resource"].get("service", {})
                base = svc.get("@id") if isinstance(svc, dict) else None
                url = "%s/full/%d,/0/default.jpg" % (base.rstrip("/"), width) if base else im["resource"]["@id"]
                lab = _label(cv.get("label"))
                out.append({"label": lab, "side": guess_side(lab), "image_url": url})
    else:  # v3
        for cv in m.get("items", []):
            lab = _label(cv.get("label"))
            for page in cv.get("items", []):
                for an in page.get("items", []):
                    body = an.get("body", {})
                    svc = body.get("service", [{}])
                    svc = svc[0] if isinstance(svc, list) and svc else svc
                    base = svc.get("id") or svc.get("@id") if isinstance(svc, dict) else None
                    url = "%s/full/%d,/0/default.jpg" % (base.rstrip("/"), width) if base else body.get("id")
                    out.append({"label": lab, "side": guess_side(lab), "image_url": url})
    return out


def _valid(b):
    from PIL import Image
    if len(b) < 1024 or not (b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n"):
        return None
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
        return im.size if min(im.size) >= 64 else None
    except Exception:
        return None


def fetch(urls, out_dir, rate=1.0, timeout=60):
    """Download urls politely into out_dir; returns {url: path or None}. Resumes from out_dir/index.csv."""
    os.makedirs(out_dir, exist_ok=True)
    idx = os.path.join(out_dir, "index.csv")
    done = {}
    if os.path.exists(idx):
        for r in csv.DictReader(open(idx)):
            done[r["url"]] = r["path"] or None
    f = open(idx, "a", newline="")
    w = csv.writer(f)
    if os.path.getsize(idx) == 0:
        w.writerow(["url", "path", "status"])
    s = requests.Session()
    last = 0.0
    for u in urls:
        if done.get(u):
            continue
        time.sleep(max(0.0, 1.0 / rate - (time.time() - last)))
        last = time.time()
        host = urllib.parse.urlparse(u).netloc
        path = os.path.join(out_dir, host, hashlib.sha1(u.encode()).hexdigest() + ".jpg")
        try:
            r = s.get(u, headers=UA, timeout=timeout)
            ok = r.ok and _valid(r.content)
        except requests.RequestException:
            ok = False
        if ok:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").write(r.content)
            done[u] = path
            w.writerow([u, path, "ok"])
        else:
            done[u] = None
            w.writerow([u, "", "fail"])
    f.close()
    return done
