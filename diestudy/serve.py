"""Live review: a local server that re-forms the dies and re-ranks the questions after every answer.

`diestudy review OUT` serves the study in OUT (written by `diestudy run`) at http://127.0.0.1:PORT/ for one reviewer
on this computer. Each question is about dies: are these two dies one, or is this die really one? It shows every
coin of both dies, then the two coins in question aligned, with overlay, flicker and a difference view; a box marks
the area of strongest local disagreement when the scorer found one (a control mark, a recut letter). Answers are
saved to OUT/decisions.json after each one, in the format `diestudy run --decisions` reads, with the coins marked
unreadable listed too.

The server answers only on 127.0.0.1, only to requests whose Host header names it, and only to posts carrying the
token of the page it served; images are served only for coins of the study.
"""
import html
import json
import os
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd

from . import batch, cluster, estimate, match, placement, review

KEY = re.compile(r"^[0-9a-f]{16}$")
DECISIONS = ("same", "different", "unsure")


def _pair(a, b):
    return (a, b) if a < b else (b, a)


class Study:
    """Dies of one scored study under the decisions made so far."""

    def __init__(self, run_dir, cache_dir=None, p_col="p", threshold=None, linkage=None, decisions_path=None):
        info_path = os.path.join(run_dir, "run.json")
        info = json.load(open(info_path)) if os.path.exists(info_path) else {}
        self.study = str(info.get("study", "die study"))
        self.threshold = float(threshold if threshold is not None else info.get("threshold", 0.5))
        self.per_group = {} if threshold is not None else dict(info.get("clustering", {}))  # "type side": "linkage t"
        self.linkage = linkage or info.get("linkage", "average")
        self.cache = cache_dir or os.path.join(run_dir, "cache")
        pairs = pd.read_csv(os.path.join(run_dir, "pairs.csv"))
        self.p_col = p_col if p_col in pairs else "p"
        coins = pd.read_csv(os.path.join(run_dir, "dies.csv"))
        coins = coins[coins.key.astype(str).str.match(KEY.pattern)]
        self.keys = set(coins.key)
        self.label = dict(zip(coins.key, (coins.label if "label" in coins else coins.coin).astype(str)))
        self.url = {k: u for k, u in zip(coins.key, coins.url)} if "url" in coins else {}
        self.groups = {(str(t), str(s)): g.key.tolist() for (t, s), g in coins.groupby(["type", "side"])}
        self.group_of = {k: g for g, ks in self.groups.items() for k in ks}
        self.extra = {}  # alignments computed on request for pairs the run did not score
        pairs = pairs[pairs.key_a.isin(self.keys) & pairs.key_b.isin(self.keys)].copy()
        pairs["type"], pairs["side"] = pairs.type.astype(str), pairs.side.astype(str)
        self.pairs = {g: s.reset_index(drop=True) for g, s in pairs.groupby(["type", "side"])}
        self.row = {}
        for g, s in self.pairs.items():
            for r in s.itertuples(index=False):
                self.row[_pair(r.key_a, r.key_b)] = r
        self.decisions_path = decisions_path or os.path.join(run_dir, "decisions.json")
        self.dec, self.unreadable, self.history = {}, set(), []
        if os.path.exists(self.decisions_path):
            raw = json.load(open(self.decisions_path))
            for r in raw.get("decisions", []):
                if r.get("decision") in DECISIONS and self._same_group(r["a"], r["b"]):
                    self.dec[_pair(r["a"], r["b"])] = r["decision"]
            self.unreadable = set(raw.get("unreadable", [])) & self.keys
        self.lock = threading.Lock()
        self.labels = {}
        for g in self.groups:
            self._form(g)
        # the measured review: coins placed in coin order into dies ranked by diestudy.placement's scores
        coin = dict(zip(coins.key, coins.coin.astype(str)))
        self.place_path = os.path.join(run_dir, "placement_review.json")
        saved = json.load(open(self.place_path)) if os.path.exists(self.place_path) else {}
        self.sessions = {}
        for g, (keys, R, T, rule, tie) in placement.load(run_dir).items():
            if g in self.groups:
                order = sorted((k for k in self.groups[g] if k not in self.unreadable), key=lambda k: (coin.get(k, ""), k))
                s = placement.Session(keys, R, T, order, tie=tie)
                s.rule = rule
                s.restore(saved.get("%s|%s" % g, []))
                self.sessions[g] = s

    def _same_group(self, a, b):
        return a != b and a in self.group_of and self.group_of.get(a) == self.group_of.get(b)

    # dies and questions
    def group_list(self):
        return sorted(self.groups)

    def dies(self, gi):
        """Dies of the gi-th group, largest first, each a list of image keys."""
        g = self.group_list()[gi]
        by = {}
        for k, d in self.labels[g].items():
            by.setdefault(d, []).append(k)
        return g, sorted((sorted(v) for v in by.values()), key=lambda v: (-len(v), v[0]))

    def _form(self, g):
        keys = [k for k in self.groups[g] if k not in self.unreadable]
        s = self.pairs.get(g)
        if s is None or not len(s):
            self.labels[g] = {k: i for i, k in enumerate(keys)}
            return
        s = s[~s.key_a.isin(self.unreadable) & ~s.key_b.isin(self.unreadable)]
        prs = list(zip(s.key_a, s.key_b))
        dec = {x: v for x, v in self.dec.items() if x[0] in keys or x[1] in keys}
        lk, t = self.linkage, self.threshold
        if "%s %s" % g in self.per_group:
            lk, t = self.per_group["%s %s" % g].split()[0], float(self.per_group["%s %s" % g].split()[1])
        self.labels[g] = cluster.form(keys, prs, s[self.p_col].values, dec, t, lk)

    def die_of(self):
        return {k: "%s|%s|%d" % (g[0], g[1], d) for g, lab in self.labels.items() for k, d in lab.items()}

    def questions(self, n=1, group=None):
        die_of = self.die_of()
        frames = []
        for g, s in self.pairs.items():
            if group is not None and g != group:
                continue
            s = s[~s.key_a.isin(self.unreadable) & ~s.key_b.isin(self.unreadable)]
            s = s[[_pair(a, b) not in self.dec for a, b in zip(s.key_a, s.key_b)]]
            frames.append(s.assign(p=s[self.p_col].astype(float)))
        if not frames:
            return []
        q = review.impact_queue(pd.concat(frames), die_of, n=n, band=(0.01, 0.99))
        out = []
        for r in q.itertuples(index=False):
            da, db = die_of[r.key_a], die_of[r.key_b]
            out.append({"a": r.key_a, "b": r.key_b, "p": round(float(r.p), 3), "why": r.why,
                        "group": "%s, %s" % (r.type, "obverse" if r.side == "obv" else "reverse"),
                        "die_a": sorted(k for k, d in die_of.items() if d == da),
                        "die_b": sorted(k for k, d in die_of.items() if d == db) if db != da else [],
                        "label_a": self.label.get(r.key_a, r.key_a), "label_b": self.label.get(r.key_b, r.key_b),
                        "url_a": review._safe_url(self.url.get(r.key_a)), "url_b": review._safe_url(self.url.get(r.key_b)),
                        "inliers": int(getattr(r, "g_inliers", 0) or 0)})
        return out

    def state(self):
        groups = []
        for g, lab in self.labels.items():
            c = estimate.counts(list(lab.values())) if lab else {"n": 0, "d": 0}
            D = estimate.esty2011(c["n"], c["d"]) if c["n"] else float("nan")
            groups.append({"group": "%s, %s" % (g[0], "obverse" if g[1] == "obv" else "reverse"), "coins": c["n"],
                           "dies": c["d"], "esty": None if not np.isfinite(D) else round(float(D), 1)})
        return {"study": self.study, "decided": len(self.dec), "unreadable": len(self.unreadable), "groups": groups}

    # changes
    def answer(self, a, b, decision):
        """A decision on any two coins of one type and side, scored by the run or not."""
        x = _pair(a, b)
        if not self._same_group(a, b) or decision not in DECISIONS:
            raise KeyError("unknown pair or decision")
        with self.lock:
            self.history.append(("pair", x, self.dec.get(x)))
            self.dec[x] = decision
            self._form(self.group_of[a])
            self._save()

    def set_unreadable(self, key, value=True):
        if key not in self.keys:
            raise KeyError("unknown coin")
        with self.lock:
            self.history.append(("coin", key, key in self.unreadable))
            (self.unreadable.add if value else self.unreadable.discard)(key)
            for g, ks in self.groups.items():
                if key in ks:
                    self._form(g)
                    if value and g in self.sessions:
                        self.sessions[g].drop(key)
            self._save()

    # the measured review
    def place_groups(self):
        return [g for g in self.group_list() if g in self.sessions]

    def place_state(self, gi):
        gs = self.place_groups()
        if not 0 <= gi < len(gs):
            raise ValueError("no such group")
        g = gs[gi]
        s = self.sessions[g]
        k = s.current()
        return {"groups": ["%s, %s" % (t, "obverse" if sd == "obv" else "reverse") for t, sd in gs], "g": gi,
                "rule": s.rule, "placed": len(s.log), "total": len(s.order), "dies": s.n_dies, "coin": k,
                "label": self.label.get(k, k) if k else None, "url": review._safe_url(self.url.get(k)) if k else None,
                "candidates": s.candidates()[:80],
                "labels": {m: self.label.get(m, m) for c in s.candidates()[:80] for m in c["members"]}}

    def place(self, gi, die, rejected):
        """Place the current coin of group gi in die (None: a new die), having said no to the dies in rejected.
        Recorded as decisions too: different from each rejected die's closest coin, same as the chosen die's."""
        with self.lock:
            g = self.place_groups()[gi]
            s = self.sessions[g]
            k = s.current()
            cands = {c["die"]: c for c in s.candidates()}
            if k is None or (die is not None and die not in cands) or any(d not in cands or d == die for d in rejected):
                raise KeyError("unknown die")
            changes = []
            for d, v in [(d, "different") for d in rejected] + ([(die, "same")] if die is not None else []):
                x = _pair(k, cands[d]["best"])
                changes.append((x, self.dec.get(x)))
                self.dec[x] = v
            s.place(die)
            self.history.append(("place", g, changes))
            self._form(g)
            self._save()
            self._save_place()

    def _save_place(self):
        tmp = self.place_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"%s|%s" % g: s.log for g, s in self.sessions.items()}, f)
        os.replace(tmp, self.place_path)

    def undo(self):
        with self.lock:
            if not self.history:
                return False
            kind, x, old = self.history.pop()
            if kind == "place":
                self.sessions[x].undo()
                for p, v in reversed(old):
                    if v is None:
                        self.dec.pop(p, None)
                    else:
                        self.dec[p] = v
                self._form(x)
                self._save_place()
            elif kind == "pair":
                if old is None:
                    self.dec.pop(x, None)
                else:
                    self.dec[x] = old
                self._form(self.group_of[x[0]])
            else:
                (self.unreadable.add if old else self.unreadable.discard)(x)
                for g, ks in self.groups.items():
                    if x in ks:
                        self._form(g)
            self._save()
            return True

    def _save(self):
        out = {"study": self.study, "decisions": [{"a": a, "b": b, "decision": d} for (a, b), d in self.dec.items()],
               "unreadable": sorted(self.unreadable)}
        tmp = self.decisions_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, self.decisions_path)

    # images
    def thumb(self, key, size=200):
        P, _ = batch.load(self.cache, key)
        return cv2.resize(P.image, (size, size), interpolation=cv2.INTER_AREA)

    def _alignment(self, a, b):
        """(M mapping b onto a, the stored row or None). A pair the run did not score is aligned now, once."""
        x = _pair(a, b)
        r = self.row.get(x)
        if r is not None:
            M = np.array([float(v) for v in str(r.M).split(",")], np.float32).reshape(2, 3)
            first = r.key_a
        else:
            if x not in self.extra:
                A, fa = batch.load(self.cache, x[0])
                B, fb = batch.load(self.cache, x[1])
                self.extra[x] = match.score_pair(A, B, fa, fb)[1]
            M, first = self.extra[x], x[0]
        if first != a:  # stored as B onto A for the other order
            M = cv2.invertAffineTransform(M)
        return M, r

    def pair_view(self, a, b, view, size=420):
        M, r = self._alignment(a, b)
        A, _ = batch.load(self.cache, a)
        B, _ = batch.load(self.cache, b)
        shp = (A.image.shape[1], A.image.shape[0])
        if view == "a":
            img = A.image
        else:
            Bw = cv2.warpAffine(B.image, M, shp, flags=cv2.INTER_LINEAR, borderValue=int(np.median(B.image)))
            img = Bw
            if view == "d":
                valid = cv2.bitwise_and(A.mask, cv2.warpAffine(B.mask, M, shp, flags=cv2.INTER_NEAREST))
                ha, hb = match.highpass(A.image), match.highpass(Bw)
                v = valid > 0
                za = (ha - ha[v].mean()) / (ha[v].std() + 1e-6)
                zb = (hb - hb[v].mean()) / (hb[v].std() + 1e-6)
                img = np.clip(np.abs(za - zb) * 60, 0, 255).astype(np.uint8)
                img[~v] = 255
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        box = str(getattr(r, "loc_box", "") or "")
        if view in ("b", "d") and r is not None and (r.key_a, r.key_b) == (a, b) and re.match(r"^\d+,\d+,\d+,\d+$", box):
            x0, y0, x1, y1 = (int(v) for v in box.split(","))
            cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 220), 3)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Die review</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#666;--acc:#3a6ea5;--ok:#2e7d32;--no:#c62828;--card:#fff;--line:#ddd}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#eee;--mut:#aaa;--card:#202020;--line:#333}}
body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
h1{font-size:17px;margin:0 0 4px;display:inline} .mut{color:var(--mut)}
button,select{font:inherit;padding:6px 12px;margin:2px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.on{border-color:var(--acc);color:var(--acc)}
.card{max-width:1180px;margin:14px auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}
.view{position:relative;width:min(46vw,360px);aspect-ratio:1}
.view img{position:absolute;inset:0;width:100%;height:100%;border-radius:50%}
.strip{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
.strip img{width:84px;height:84px;border-radius:50%;border:3px solid transparent;cursor:pointer}
.strip img.focus,.strip img.sel{border-color:var(--acc)}
.die{border-bottom:1px solid var(--line);padding:6px 0}
.lab{font-size:12px;color:var(--mut);margin-top:4px} table{border-collapse:collapse;font-size:13px}
td,th{padding:2px 8px;border-bottom:1px solid var(--line);text-align:right} td:first-child,th:first-child{text-align:left}
</style></head><body>
<header><h1>Die review: <span id="title"></span></h1>
<button id="tq" class="on">Questions</button><button id="td">Dies</button><button id="tp">Place</button>
<span class="mut">decided <b id="done"></b> &middot; unreadable <b id="unr"></b> &middot; keys: <b>S</b> same die,
<b>D</b> different, <b>U</b> unsure, <b>X</b>/<b>Y</b> coin A/B unreadable, <b>Z</b> undo, <b>F</b> flicker</span></header>
<div id="qview"><div class="card" id="card">Loading.</div></div>
<div id="dview" hidden><div class="card"><select id="gsel"></select>
<span class="mut">Click two coins to compare them and decide; any two coins of the group, asked or not.</span>
<div id="cmp"></div></div><div class="card" id="dies"></div></div>
<div id="pview" hidden><div class="card"><select id="psel"></select>
<span class="mut">Each coin in turn, with the dies found so far in rank order. Place it, or start a new die.
Keys: <b>S</b> same die, <b>D</b> not this die, <b>N</b> new die, <b>X</b> unreadable, <b>Z</b> undo.</span>
<div id="pcard"></div></div></div>
<div class="card"><b>Dies so far</b><table id="groups"></table></div>
<script nonce="__NONCE__">
const TOKEN = "__TOKEN__";
let cur = null, flick = null, mode = "q", gi = 0, sel = [];
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
async function post(path, body){
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json", "X-Token": TOKEN}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(await r.text()); return r.json(); }
function strip(keys, focus){ return keys.map(k => `<img src="/img/${k}.jpg" alt="" data-key="${k}" class="${k === focus ? "focus" : ""}">`).join(""); }
function pairViews(a, b, la, lb){ return `<div class="row" style="margin-top:8px">
   <div><div class="view"><img src="/pair/${a}/${b}/a.jpg" alt="coin A"></div><div class="lab">A: ${esc(la)}</div></div>
   <div><div class="view"><img src="/pair/${a}/${b}/b.jpg" alt="coin B aligned to A"></div><div class="lab">B: ${esc(lb)}, aligned to A</div></div>
   <div><div class="view"><img src="/pair/${a}/${b}/a.jpg" alt=""><img id="top" src="/pair/${a}/${b}/b.jpg" alt="" style="opacity:.5"></div>
    <div class="lab">overlay <input id="op" type="range" min="0" max="100" value="50"> <button id="bf">flicker (F)</button></div></div>
   <div><div class="view"><img src="/pair/${a}/${b}/d.jpg" alt="difference"></div><div class="lab">difference of fine detail (dark = agree; box = strongest local disagreement)</div></div>
  </div>`; }
function wireViews(){
  if (flick) { clearInterval(flick); flick = null; }
  const bf = $("bf"); if (bf) bf.onclick = toggleFlicker;
  const op = $("op"); if (op) op.oninput = e => { $("top").style.opacity = e.target.value / 100; }; }
function showState(st){
  $("title").textContent = st.study; $("done").textContent = st.decided; $("unr").textContent = st.unreadable;
  $("groups").innerHTML = "<tr><th>Group</th><th>Coins</th><th>Dies</th><th>Esty 2011</th></tr>" +
    st.groups.map(g => `<tr><td>${esc(g.group)}</td><td>${g.coins}</td><td>${g.dies}</td><td>${g.esty === null ? "-" : g.esty}</td></tr>`).join(""); }
function show(res){
  showState(res.state); cur = (res.next || [])[0] || null;
  if (!cur) { $("card").innerHTML = "No open questions: every doubtful link is decided. The Dies view lets you check any two coins."; return; }
  const q = cur, two = q.die_b.length > 0;
  $("card").innerHTML = `
  <div class="row" style="justify-content:space-between"><div><b>${esc(q.group)}</b>: ${esc(q.why)}<br>
   <span class="mut">link probability</span> <b>${q.p.toFixed(2)}</b> &middot; <span class="mut">${q.inliers} points agree within 3 px</span><br>
   ${q.url_a ? `<a href="${q.url_a}" target="_blank" rel="noopener">record A</a> ` : ""}${q.url_b ? `<a href="${q.url_b}" target="_blank" rel="noopener">record B</a>` : ""}</div>
   <div><button id="bs">Same die (S)</button><button id="bd">Different (D)</button><button id="bu">Unsure (U)</button>
   <button id="bz">Undo (Z)</button></div></div>
  <div class="lab">${two ? "die of A" : "the die"} (${q.die_a.length} coins)</div><div class="strip">${strip(q.die_a, q.a)}</div>
  ${two ? `<div class="lab">die of B (${q.die_b.length} coins)</div><div class="strip">${strip(q.die_b, q.b)}</div>` : ""}
  ${pairViews(q.a, q.b, q.label_a, q.label_b)}`;
  $("bs").onclick = () => answer("same"); $("bd").onclick = () => answer("different");
  $("bu").onclick = () => answer("unsure"); $("bz").onclick = undo; wireViews(); }
async function loadDies(){
  const r = await (await fetch("/api/dies?g=" + gi)).json();
  $("gsel").innerHTML = r.groups.map((g, i) => `<option value="${i}" ${i === r.g ? "selected" : ""}>${esc(g)}</option>`).join("");
  $("dies").innerHTML = r.dies.map((d, i) => `<div class="die"><span class="lab">die ${i + 1} (${d.length} coin${d.length > 1 ? "s" : ""})</span>
    <div class="strip">${strip(d, null)}</div></div>`).join("");
  window.LABELS = r.labels; markSel(); }
function markSel(){ document.querySelectorAll("#dies img").forEach(im => im.classList.toggle("sel", sel.includes(im.dataset.key)));
  if (sel.length < 2) { $("cmp").innerHTML = sel.length ? `<p class="mut">Coin A: ${esc(LABELS[sel[0]] || sel[0])}. Click a second coin.</p>` : ""; return; }
  const [a, b] = sel;
  $("cmp").innerHTML = `<div style="margin-top:8px"><button id="cs">Same die (S)</button><button id="cd">Different (D)</button>
    <button id="cu">Unsure (U)</button><button id="cx">A unreadable (X)</button><button id="cy">B unreadable (Y)</button>
    <button id="cc">Clear</button></div>${pairViews(a, b, LABELS[a] || a, LABELS[b] || b)}`;
  $("cs").onclick = () => decide("same"); $("cd").onclick = () => decide("different"); $("cu").onclick = () => decide("unsure");
  $("cx").onclick = () => mark(a); $("cy").onclick = () => mark(b); $("cc").onclick = () => { sel = []; markSel(); }; wireViews(); }
async function decide(d){ if (sel.length < 2) return; const res = await post("/api/answer", {a: sel[0], b: sel[1], decision: d});
  sel = []; showState(res.state); cur = (res.next || [])[0] || null; await loadDies(); }
async function mark(k){ const res = await post("/api/unreadable", {key: k, value: true}); sel = []; showState(res.state); await loadDies(); }
async function answer(d){ if (cur) show(await post("/api/answer", {a: cur.a, b: cur.b, decision: d})); }
async function unreadable(k){ if (k) show(await post("/api/unreadable", {key: k, value: true})); }
async function undo(){ const res = await post("/api/undo", {}); show(res); if (mode === "d") await loadDies(); if (mode === "p") await loadPlace(); }
let pl = null, pj = 0, rej = [], pg = 0;
async function loadPlace(){ const r = await (await fetch("/api/place?g=" + pg)).json(); showState(r.state); showPlace(r.place); }
function showPlace(p){ pl = p; pj = 0; rej = [];
  if (!p) { $("pcard").innerHTML = "<p>This run has no placement scores: run it again with this version of diestudy.</p>"; return; }
  pg = p.g; $("psel").innerHTML = p.groups.map((g, i) => `<option value="${i}" ${i === p.g ? "selected" : ""}>${esc(g)}</option>`).join("");
  renderPlace(); }
function renderPlace(){ const p = pl;
  const head = `<p class="mut">coin ${Math.min(p.placed + 1, p.total)} of ${p.total} &middot; ${p.dies} dies so far &middot; ranking ${esc(p.rule)}</p>`;
  if (!p.coin) { $("pcard").innerHTML = head + "<p>Every coin of this group is placed.</p><button id=\"pz\">Undo (Z)</button>"; $("pz").onclick = undo; return; }
  const coin = `<div class="lab">coin to place: ${esc(p.label)} ${p.url ? `<a href="${p.url}" target="_blank" rel="noopener">record</a>` : ""}</div>
    <div class="strip"><img src="/img/${p.coin}.jpg" alt="coin to place"></div>`;
  const c = p.candidates[pj];
  if (!c) { $("pcard").innerHTML = head + coin + `<p>${p.candidates.length ? "No die left." : "The first die."}</p>
    <button id="pn">New die (N)</button><button id="px">Unreadable (X)</button><button id="pz">Undo (Z)</button>`; wirePlace(); return; }
  $("pcard").innerHTML = head + coin + (c.asked ? "" : `<p class="mut">No die left above the stop score: the review would start a new die here. New die (N), or keep searching (D).</p>`) +
    `<div class="lab">die ${c.die + 1} (${c.members.length} coin${c.members.length > 1 ? "s" : ""}), ${pj + 1} of ${p.candidates.length} in rank order</div>
    <div class="strip">${strip(c.members, c.best)}</div>
    <div><button id="ps">Same die (S)</button><button id="pd">Not this die (D)</button><button id="pn">New die (N)</button>
    <button id="px">Unreadable (X)</button><button id="pz">Undo (Z)</button></div>
    ${pairViews(p.coin, c.best, p.label, p.labels[c.best] || c.best)}`;
  wirePlace(); wireViews(); }
function wirePlace(){ const on = (id, f) => { const b = $(id); if (b) b.onclick = f; };
  on("ps", () => placeIn(pl.candidates[pj].die)); on("pd", notThis); on("pn", () => placeIn(null));
  on("px", async () => { const r = await post("/api/unreadable", {key: pl.coin, value: true}); await loadPlace(); });
  on("pz", undo); }
async function placeIn(die){ const r = await post("/api/place", {g: pg, die: die, rejected: rej}); showState(r.state); showPlace(r.place); }
function notThis(){ if (!pl || !pl.candidates[pj]) return; rej.push(pl.candidates[pj].die); pj++; renderPlace(); }
function toggleFlicker(){ const t = $("top"); if (!t) return;
  if (flick){ clearInterval(flick); flick = null; t.style.opacity = .5; return; }
  let on = true; flick = setInterval(() => { on = !on; t.style.opacity = on ? 1 : 0; }, 450); }
function setMode(m){ mode = m; $("qview").hidden = m !== "q"; $("dview").hidden = m !== "d"; $("pview").hidden = m !== "p";
  $("tq").classList.toggle("on", m === "q"); $("td").classList.toggle("on", m === "d"); $("tp").classList.toggle("on", m === "p");
  if (m === "d") loadDies(); else if (m === "p") loadPlace(); else fetch("/api/next").then(r => r.json()).then(show); }
$("tq").onclick = () => setMode("q"); $("td").onclick = () => setMode("d"); $("tp").onclick = () => setMode("p");
$("psel").onchange = e => { pg = +e.target.value; loadPlace(); };
$("gsel").onchange = e => { gi = +e.target.value; sel = []; loadDies(); };
$("dies").addEventListener("click", e => { const k = e.target.dataset && e.target.dataset.key; if (!k) return;
  sel = sel.includes(k) ? sel.filter(x => x !== k) : sel.concat([k]).slice(-2); markSel(); });
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === "z") return undo(); if (k === "f") return toggleFlicker();
  if (mode === "p") { if (!pl || !pl.coin) return;
    if (k === "s" && pl.candidates[pj]) placeIn(pl.candidates[pj].die); else if (k === "d") notThis();
    else if (k === "n") placeIn(null); else if (k === "x") $("px").click(); return; }
  if (mode === "d") { if (k === "s") decide("same"); else if (k === "d") decide("different"); else if (k === "u") decide("unsure");
    else if (k === "x" && sel[0]) mark(sel[0]); else if (k === "y" && sel[1]) mark(sel[1]); return; }
  if (k === "s") answer("same"); else if (k === "d") answer("different"); else if (k === "u") answer("unsure");
  else if (k === "x") unreadable(cur && cur.a); else if (k === "y") unreadable(cur && cur.b); });
fetch("/api/next").then(r => r.json()).then(show);
</script></body></html>"""


def make_handler(study, token, port):
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}

    class Handler(BaseHTTPRequestHandler):
        server_version = "diestudy"

        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype, nonce=None):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if nonce:
                self.send_header("Content-Security-Policy", "default-src 'none'; img-src 'self'; connect-src 'self'; "
                                 "style-src 'unsafe-inline'; script-src 'nonce-%s'; base-uri 'none'; form-action 'none'" % nonce)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj), "application/json")

        def _jpg(self, img):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            self._send(200, buf.tobytes(), "image/jpeg")

        def _reply(self):
            return {"next": study.questions(1), "state": study.state()}

        def do_GET(self):
            if self.headers.get("Host", "") not in hosts:
                return self._send(403, "forbidden", "text/plain")
            u = urlparse(self.path)
            parts = u.path.split("/")
            try:
                if u.path == "/":
                    nonce = secrets.token_urlsafe(12)
                    page = PAGE.replace("__TOKEN__", token).replace("__NONCE__", nonce)
                    return self._send(200, page, "text/html; charset=utf-8", nonce=nonce)
                if u.path == "/api/dies":
                    gi = int(parse_qs(u.query).get("g", ["0"])[0])
                    names = ["%s, %s" % (t, "obverse" if s == "obv" else "reverse") for t, s in study.group_list()]
                    if not 0 <= gi < len(names):
                        raise ValueError("no such group")
                    g, dies = study.dies(gi)
                    labels = {k: study.label.get(k, k) for d in dies for k in d}
                    return self._json({"groups": names, "g": gi, "dies": dies, "labels": labels})
                if u.path == "/api/state":
                    return self._json(study.state())
                if u.path == "/api/place":
                    gi = int(parse_qs(u.query).get("g", ["0"])[0])
                    if not study.sessions:
                        return self._json({"place": None, "state": study.state()})
                    return self._json({"place": study.place_state(gi), "state": study.state()})
                if u.path == "/api/next":
                    n = max(1, min(50, int(parse_qs(u.query).get("n", ["1"])[0])))
                    return self._json({"next": study.questions(n), "state": study.state()})
                if len(parts) == 3 and parts[1] == "img" and parts[2].endswith(".jpg"):
                    k = parts[2][:-4]
                    if KEY.match(k) and k in study.keys:
                        return self._jpg(study.thumb(k))
                if len(parts) == 5 and parts[1] == "pair" and parts[4] in ("a.jpg", "b.jpg", "d.jpg"):
                    a, b = parts[2], parts[3]
                    if KEY.match(a) and KEY.match(b) and study._same_group(a, b):
                        return self._jpg(study.pair_view(a, b, parts[4][0]))
            except (ValueError, KeyError, IndexError):
                return self._send(400, "bad request", "text/plain")
            return self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.headers.get("Host", "") not in hosts or not secrets.compare_digest(
                    self.headers.get("X-Token", ""), token):
                return self._send(403, "forbidden", "text/plain")
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._send(415, "json only", "text/plain")
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 4096:
                return self._send(413, "too large", "text/plain")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/answer":
                    study.answer(str(body["a"]), str(body["b"]), str(body["decision"]))
                elif path == "/api/unreadable":
                    study.set_unreadable(str(body["key"]), bool(body.get("value", True)))
                elif path == "/api/undo":
                    study.undo()
                elif path == "/api/place":
                    gi = int(body["g"])
                    die = None if body.get("die") is None else int(body["die"])
                    study.place(gi, die, [int(d) for d in body.get("rejected", [])][:500])
                    return self._json({"place": study.place_state(gi), "state": study.state()})
                else:
                    return self._send(404, "not found", "text/plain")
            except (ValueError, KeyError, TypeError, IndexError):
                return self._send(400, "bad request", "text/plain")
            return self._json(self._reply())

    return Handler


def server(run_dir, port=8765, cache=None, **kw):
    """The study and an HTTP server bound to 127.0.0.1 (not started). port=0 picks a free port."""
    study = Study(run_dir, cache, **kw)
    token = secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), None)
    httpd.RequestHandlerClass = make_handler(study, token, httpd.server_address[1])
    return study, httpd, token


def serve(run_dir, port=8765, cache=None, open_browser=False):
    study, httpd, _ = server(run_dir, port, cache)
    url = "http://127.0.0.1:%d/" % httpd.server_address[1]
    print("review %s at %s (Ctrl+C to stop); answers go to %s" % (study.study, url, study.decisions_path))
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
