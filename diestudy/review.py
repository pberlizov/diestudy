"""Browser review page for doubtful pairs: the numismatist decides, the model learns nothing it was not told.

One static folder: index.html plus JPEGs. No server, no network, works offline. For each pair it shows both sides,
an overlay with an opacity slider, a flicker view and a difference image, all after alignment, with the model's
link probability. Keys: S same die, D different, U unsure, arrows to move. Decisions live in the browser's
storage and download as decisions.json, which `diestudy` reads back as must-link and cannot-link constraints.
"""
import html
import json
import os

import cv2
import numpy as np
import pandas as pd

from . import batch, match, prep

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Die review</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#666;--acc:#3a6ea5;--ok:#2e7d32;--no:#c62828;--un:#8d6e00;--card:#fff;--line:#ddd}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#eee;--mut:#aaa;--card:#202020;--line:#333}}
body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
h1{font-size:17px;margin:0 0 4px} .mut{color:var(--mut)} button{font:inherit;padding:6px 12px;margin:2px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
.card{max-width:1100px;margin:16px auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}
.view{position:relative;width:min(48vw,420px);aspect-ratio:1}
.view img{position:absolute;inset:0;width:100%;height:100%;border-radius:50%}
.lab{font-size:12px;color:var(--mut);margin-top:4px}
.same{color:var(--ok)} .different{color:var(--no)} .unsure{color:var(--un)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:160px;display:inline-block;vertical-align:middle}
.bar>i{display:block;height:100%;background:var(--acc)}
</style></head><body>
<header><h1>Die review: <span id="title"></span></h1>
<div class="mut">Pair <b id="pos"></b> of <b id="tot"></b> &middot; decided <b id="done"></b> &middot;
keys: <b>S</b> same die, <b>D</b> different, <b>U</b> unsure, <b>&larr;/&rarr;</b> move, <b>F</b> flicker</div>
<div><button onclick="go(-1)">&larr; Previous</button><button onclick="go(1)">Next &rarr;</button>
<button onclick="nextOpen()">Next undecided</button><button onclick="dl()">Download decisions.json</button>
<label class="mut"><input type="file" accept=".json" onchange="imp(this)"> import decisions</label></div></header>
<div class="card" id="card"></div>
<script>
const DATA = __DATA__;
const KEY = "diestudy:" + DATA.study;
let dec = {}; try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
for (const [k, v] of Object.entries(DATA.prior || {})) if (!(k in dec)) dec[k] = v;
let i = 0, flick = null;
const pid = p => p.a + "|" + p.b;
function save(){ try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} }
function render(){
  const p = DATA.pairs[i], d = dec[pid(p)] || "";
  document.getElementById("title").textContent = DATA.study;
  document.getElementById("pos").textContent = i + 1;
  document.getElementById("tot").textContent = DATA.pairs.length;
  document.getElementById("done").textContent = Object.keys(dec).length;
  if (flick) { clearInterval(flick); flick = null; }
  document.getElementById("card").innerHTML = `
  <div class="row" style="justify-content:space-between"><div>
   <b>${p.label_a}</b> &nbsp;vs&nbsp; <b>${p.label_b}</b><br>
   <span class="mut">model link probability</span> <span class="bar"><i style="width:${(100*p.p).toFixed(0)}%"></i></span>
   <b>${p.p.toFixed(2)}</b> &middot; <span class="mut">aligned by ${p.align}, ${p.inliers} points agree within 3 px</span>
   ${p.why ? '&middot; <span class="mut">why asked: ' + p.why + '</span>' : ''}<br>
   ${p.url_a ? '<a href="' + p.url_a + '" target="_blank" rel="noopener">record A</a> ' : ''}${p.url_b ? '<a href="' + p.url_b + '" target="_blank" rel="noopener">record B</a>' : ''}<br>
   decision: <b class="${d}">${d || "none"}</b></div>
   <div><button onclick="set('same')">Same die (S)</button><button onclick="set('different')">Different (D)</button>
   <button onclick="set('unsure')">Unsure (U)</button></div></div>
  <div class="row" style="margin-top:10px">
   <div><div class="view"><img src="${p.img_a}" alt="side A"></div><div class="lab">A: ${p.label_a}</div></div>
   <div><div class="view"><img src="${p.img_b}" alt="side B aligned to A"></div><div class="lab">B, aligned to A</div></div>
   <div><div class="view" id="ov"><img src="${p.img_a}" alt=""><img id="top" src="${p.img_b}" alt="" style="opacity:.5"></div>
     <div class="lab">overlay <input type="range" min="0" max="100" value="50" oninput="document.getElementById('top').style.opacity=this.value/100">
     <button onclick="toggleFlicker()">flicker (F)</button></div></div>
   <div><div class="view"><img src="${p.img_diff}" alt="difference"></div><div class="lab">difference of fine detail (dark = agree)</div></div>
  </div>`;
}
function set(v){ dec[pid(DATA.pairs[i])] = v; save(); go(1); }
function go(s){ i = Math.max(0, Math.min(DATA.pairs.length - 1, i + s)); render(); }
function nextOpen(){ for (let k = 1; k <= DATA.pairs.length; k++){ const j = (i + k) % DATA.pairs.length; if (!(pid(DATA.pairs[j]) in dec)) { i = j; render(); return; } } }
function toggleFlicker(){ const t = document.getElementById("top"); if (flick){ clearInterval(flick); flick = null; t.style.opacity = .5; return; }
  let on = true; flick = setInterval(() => { on = !on; t.style.opacity = on ? 1 : 0; }, 450); }
function dl(){ const out = {study: DATA.study, decisions: Object.entries(dec).map(([k, v]) => { const [a, b] = k.split("|"); return {a, b, decision: v}; })};
  const u = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  const l = document.createElement("a"); l.href = u; l.download = "decisions.json"; l.click(); }
function imp(el){ const f = el.files[0]; if (!f) return; f.text().then(t => { const o = JSON.parse(t);
  for (const r of o.decisions || []) dec[r.a + "|" + r.b] = r.decision; save(); render(); }); }
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase(); if (k === "s") set("same"); else if (k === "d") set("different"); else if (k === "u") set("unsure");
  else if (e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1); else if (k === "f") toggleFlicker(); });
render();
</script></body></html>"""


def _jpg(path, img, q=88):
    prep.save_image(path, img, [cv2.IMWRITE_JPEG_QUALITY, q])


def _safe_url(u):
    u = str(u or "")
    return html.escape(u, quote=True) if u.startswith(("http://", "https://")) else ""


def build(pairs, cache_dir, out_dir, study, labels=None, prior=None, size=420, urls=None):
    """pairs: DataFrame with key_a, key_b, p, M (comma list), align, n_inliers. labels: key -> display name;
    urls: key -> record URL (shown as a link; only http and https are kept)."""
    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    labels = labels or {}
    urls = urls or {}
    items = []
    for n, r in enumerate(pairs.itertuples(index=False)):
        A, _ = batch.load(cache_dir, r.key_a)
        B, _ = batch.load(cache_dir, r.key_b)
        M = np.array([float(v) for v in str(r.M).split(",")], np.float32).reshape(2, 3)
        shp = (A.image.shape[1], A.image.shape[0])
        Bw = cv2.warpAffine(B.image, M, shp, flags=cv2.INTER_LINEAR, borderValue=int(np.median(B.image)))
        valid = cv2.bitwise_and(A.mask, cv2.warpAffine(B.mask, M, shp, flags=cv2.INTER_NEAREST))
        ha, hb = match.highpass(A.image), match.highpass(Bw)
        za = (ha - ha[valid > 0].mean()) / (ha[valid > 0].std() + 1e-6)
        zb = (hb - hb[valid > 0].mean()) / (hb[valid > 0].std() + 1e-6)
        diff = np.clip(np.abs(za - zb) * 60, 0, 255).astype(np.uint8)
        diff[valid == 0] = 255
        base = "p%05d" % n
        for tag, img in (("a", A.image), ("b", Bw), ("d", diff)):
            _jpg(os.path.join(out_dir, "img", "%s_%s.jpg" % (base, tag)), cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
        kind = getattr(r, "why", "")
        items.append({"a": r.key_a, "b": r.key_b, "p": float(r.p), "align": html.escape(str(r.align)),
                      "inliers": int(getattr(r, "g_inliers", r.n_inliers)),
                      "label_a": html.escape(labels.get(r.key_a, r.key_a)), "label_b": html.escape(labels.get(r.key_b, r.key_b)),
                      "url_a": _safe_url(urls.get(r.key_a)), "url_b": _safe_url(urls.get(r.key_b)),
                      "why": html.escape(str(kind)) if isinstance(kind, str) else "",
                      "img_a": "img/%s_a.jpg" % base, "img_b": "img/%s_b.jpg" % base, "img_diff": "img/%s_d.jpg" % base})
    data = {"study": study, "pairs": items, "prior": prior or {}}
    page = PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    return os.path.join(out_dir, "index.html")


def merge_decisions(paths):
    """Combine several reviewers' decisions.json files. Pairs on which reviewers disagree (same vs different) are
    left out and returned for discussion; 'unsure' never overrides a firm answer."""
    votes = {}
    for p in paths:
        for (a, b), d in read_decisions(p).items():
            key = tuple(sorted((a, b)))
            votes.setdefault(key, {}).setdefault(d, []).append(os.path.basename(p))
    merged, disputed = {}, []
    for key, v in votes.items():
        firm = {d for d in v if d in ("same", "different")}
        if len(firm) == 1:
            merged[key] = firm.pop()
        elif len(firm) == 2:
            disputed.append({"a": key[0], "b": key[1], "same": v["same"], "different": v["different"]})
        else:
            merged[key] = "unsure"
    return merged, disputed


def write_decisions(path, decisions, study="merged"):
    json.dump({"study": study, "decisions": [{"a": a, "b": b, "decision": d} for (a, b), d in decisions.items()]},
              open(path, "w"), indent=1)


def read_decisions(path):
    """decisions.json -> {(a, b): 'same' | 'different' | 'unsure'}"""
    d = json.load(open(path))
    return {(r["a"], r["b"]): r["decision"] for r in d.get("decisions", [])}


def queue(pairs, p_col="p", n=300, band=(0.05, 0.95)):
    """Pairs worth a human look: inside the uncertainty band, most uncertain first."""
    q = pairs[(pairs[p_col] >= band[0]) & (pairs[p_col] <= band[1])].copy()
    q["_u"] = (q[p_col] - 0.5).abs()
    return q.sort_values("_u").head(n).drop(columns="_u")


def impact_queue(pairs, die_of, p_col="p", n=300, band=(0.05, 0.95)):
    """Pairs whose answer changes the die count, in the order that saves the reviewer most time.

    Cross-die pairs inside the band: a 'same' would merge two dies. Weakest internal link of each die: a
    'different' may split it. Priority grows with closeness to 0.5 and with the coins involved."""
    q = pairs[(pairs[p_col] >= band[0]) & (pairs[p_col] <= band[1])].copy()
    if len(q) == 0:
        return q
    da = q.key_a.map(die_of)
    db = q.key_b.map(die_of)
    same = (da == db).values
    # splits: the weakest link inside each die; answering 'different' splits it, so the chance of a change is 1 - p
    inside = q[same].assign(_die=da[same]).sort_values(p_col).groupby("_die").head(1).drop(columns="_die")
    inside["why"] = "weakest link inside a die"
    inside["priority"] = 1 - inside[p_col]
    # merges: one question per pair of dies, about their best-matching coins; 'same' merges, chance of a change = p
    cross = q[~same].copy()
    cross["_dd"] = [tuple(sorted((str(x), str(y)))) for x, y in zip(da[~same], db[~same])]
    cross = cross.sort_values(p_col, ascending=False).groupby("_dd").head(1).drop(columns="_dd")
    cross["why"] = "possible merge of two dies"
    cross["priority"] = cross[p_col]
    return pd.concat([inside, cross]).sort_values("priority", ascending=False).head(n)
