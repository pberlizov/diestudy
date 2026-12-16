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

from . import batch, match, prep, style

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>diestudy review</title>
<style>
__FONTS__
__CSS__
.bar{position:sticky;top:0;z-index:3;display:flex;align-items:center;flex-wrap:wrap;gap:22px;padding:10px 28px;
background:var(--paper);border-bottom:1px solid var(--ink)}
.brand{font-weight:600;font-size:16px}
.study{color:var(--mute);font-size:14px}
.tally{margin-left:auto;font-size:13px;color:var(--mute)} .tally b{color:var(--ink)}
.nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.nav button{padding:5px 10px;font-size:13px}
.nav label{font-size:13px;color:var(--mute)}
main{max-width:1320px;margin:0 auto;padding:28px 28px 64px}
.qhead{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;padding-bottom:18px;
border-bottom:1px solid var(--rule)}
.kicker{font-size:12px;letter-spacing:.09em;text-transform:uppercase;color:var(--mute);margin-bottom:6px}
.prob{min-width:220px;text-align:right}
.prob span{display:block;font-size:12px;color:var(--mute)}
.prob b{font-size:34px;font-weight:600;font-variant-numeric:tabular-nums}
.prob i{display:block;height:3px;background:var(--rule);margin-top:6px} .prob i>s{display:block;height:100%;background:var(--ink)}
.meta{font-size:13px;color:var(--mute);margin-top:6px} .meta a{margin-right:14px}
.views{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:24px}
@media (max-width:1000px){.views{grid-template-columns:repeat(2,minmax(0,1fr))}}
.view{position:relative;aspect-ratio:1;background:var(--panel)}
.view img{position:absolute;inset:0;width:100%;height:100%}
.lab{display:flex;justify-content:space-between;align-items:center;gap:8px;min-height:30px;font-size:12px;color:var(--mute)}
.lab input[type=range]{width:96px;accent-color:var(--ink)} .lab button{padding:3px 8px;font-size:12px}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:26px;padding-top:20px;border-top:1px solid var(--rule)}
.actions button{padding:10px 18px}
.answer{font-size:13px;color:var(--mute);margin-left:auto;align-self:center}
.answer b.same{color:var(--same)} .answer b.different{color:var(--diff)}
</style></head><body>
<header class="bar"><div class="brand">diestudy</div><div class="study" id="title"></div>
<div class="nav"><button onclick="go(-1)">Previous</button><button onclick="go(1)">Next</button>
<button onclick="nextOpen()">Next undecided</button><button onclick="dl()">Save decisions.json</button>
<label>Load decisions <input type="file" accept=".json" onchange="imp(this)"></label></div>
<div class="tally">Pair <b id="pos"></b> of <b id="tot"></b>, <b id="done"></b> decided</div></header>
<main id="card"></main>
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
  <div class="qhead"><div><div class="kicker">${p.why || "Pair"}</div><h1>${p.label_a} and ${p.label_b}</h1>
   <div class="meta">${p.inliers} matching points${p.url_a ? ' <a href="' + p.url_a + '" target="_blank" rel="noopener">record A</a>' : ''}${p.url_b ? '<a href="' + p.url_b + '" target="_blank" rel="noopener">record B</a>' : ''}</div></div>
   <div class="prob"><span>Link probability</span><b>${p.p.toFixed(2)}</b><i><s style="width:${(100 * p.p).toFixed(0)}%"></s></i></div></div>
  <div class="views">
   <div><div class="view"><img src="${p.img_a}" alt="coin A"></div><div class="lab"><span>A&ensp;${p.label_a}</span></div></div>
   <div><div class="view"><img src="${p.img_b}" alt="coin B aligned to coin A"></div><div class="lab"><span>B&ensp;${p.label_b}, aligned</span></div></div>
   <div><div class="view"><img src="${p.img_a}" alt=""><img id="top" src="${p.img_b}" alt="" style="opacity:.5"></div>
     <div class="lab"><span>Overlay</span><span><input type="range" min="0" max="100" value="50" aria-label="overlay" oninput="document.getElementById('top').style.opacity=this.value/100">
     <button onclick="toggleFlicker()">Flicker<kbd>F</kbd></button></span></div></div>
   <div><div class="view"><img src="${p.img_diff}" alt="difference of fine detail"></div><div class="lab"><span>Difference</span><span>dark areas agree</span></div></div>
  </div>
  <div class="actions"><button class="same" onclick="set('same')">Same die<kbd>S</kbd></button><button class="diff" onclick="set('different')">Different<kbd>D</kbd></button>
   <button onclick="set('unsure')">Unsure<kbd>U</kbd></button><span class="answer">${d ? 'Answer <b class="' + d + '">' + d + '</b>' : 'Not decided'}</span></div>`;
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
    fonts = "../" + style.copy_fonts(os.path.dirname(os.path.abspath(out_dir)))
    page = (PAGE.replace("__FONTS__", style.font_faces(fonts)).replace("__CSS__", style.css())
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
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
    inside["why"] = "Weakest link of a die"
    inside["priority"] = 1 - inside[p_col]
    # merges: one question per pair of dies, about their best-matching coins; 'same' merges, chance of a change = p
    cross = q[~same].copy()
    cross["_dd"] = [tuple(sorted((str(x), str(y)))) for x, y in zip(da[~same], db[~same])]
    cross = cross.sort_values(p_col, ascending=False).groupby("_dd").head(1).drop(columns="_dd")
    cross["why"] = "Are these two dies one?"
    cross["priority"] = cross[p_col]
    return pd.concat([inside, cross]).sort_values("priority", ascending=False).head(n)
