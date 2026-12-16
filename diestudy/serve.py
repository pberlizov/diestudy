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

from . import batch, cluster, default_jobs, estimate, match, placement, review, style

KEY = re.compile(r"^[0-9a-f]{16}$")
BOX = re.compile(r"^\d+,\d+,\d+,\d+$")  # loc_box: the area of strongest local disagreement, x0,y0,x1,y1
DECISIONS = ("same", "different", "unsure")


def _pair(a, b):
    return (a, b) if a < b else (b, a)


class Study:
    """Dies of one scored study under the decisions made so far."""

    def __init__(self, run_dir, cache_dir=None, p_col="p", threshold=None, linkage=None, decisions_path=None):
        self.run_dir = run_dir
        self._args = (cache_dir, p_col, threshold, linkage, decisions_path)
        info_path = os.path.join(run_dir, "run.json")
        info = json.load(open(info_path)) if os.path.exists(info_path) else {}
        self.study = str(info.get("study", "die study"))
        self.threshold = float(threshold if threshold is not None else info.get("threshold", 0.5))
        self.per_group = {} if threshold is not None else dict(info.get("clustering", {}))  # "type side": "linkage t"
        self.linkage = linkage or info.get("linkage", "average")
        # the run's own cache folder, recorded in run.json, unless another is given
        self.cache = cache_dir or next(
            (c for c in (info.get("cache"), os.path.join(run_dir, "cache")) if c and os.path.isdir(c)),
            os.path.join(run_dir, "cache"))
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
                order = sorted(self.groups[g], key=lambda k: (coin.get(k, ""), k))
                s = placement.Session(keys, R, T, order, tie=tie)
                for k in self.unreadable:
                    s.drop(k)
                s.rule = rule
                s.restore(saved.get("%s|%s" % g, []))
                self.sessions[g] = s
        # the die-pair prior: a reverse set ranks first the dies already placed with the coin's placed obverse die.
        # Under top3_diffused on both sides the two sides are placed together (placement.link_sides): each side's
        # prior reads the other's dies, and the side the ranking is surer of goes first (placement.next_side).
        self.coin, self.joint = coin, set()
        for (typ, side), s in self.sessions.items():
            obv = self.sessions.get((typ, "obv"))
            if side == "rev" and obv is not None and s.rule == obv.rule == "top3_diffused":
                placement.link_sides(obv, s, coin)
                self.joint.add(typ)
        rev_of = {(coin[k], g[0]): k for g, ks in self.groups.items() if g[1] == "rev" for k in ks if k in coin}
        for (typ, side), s in self.sessions.items():
            obv = self.sessions.get((typ, "obv"))
            if side == "rev" and obv is not None and typ not in self.joint:
                s.other = (lambda o=obv, t=typ: {rev_of[(coin[k], t)]: d for k, d in o.log
                                                  if (coin.get(k), t) in rev_of})
                s._rebuild()

    def _same_group(self, a, b):
        return a != b and a in self.group_of and self.group_of.get(a) == self.group_of.get(b)

    def reload(self):
        """Read the study folder again after a rerun; the answers are in decisions.json, the undo history starts over."""
        fresh = Study(self.run_dir, *self._args)
        with self.lock:
            self.__dict__.update({k: v for k, v in fresh.__dict__.items() if k != "lock"})

    def files(self):
        """The study's result files and whether answers were given after the report was written."""
        path = {n: os.path.join(self.run_dir, f) for n, f in FILES.items()}
        have = {n: os.path.exists(p) for n, p in path.items()}
        stale = have["report"] and os.path.exists(self.decisions_path) and \
            os.path.getmtime(self.decisions_path) > os.path.getmtime(path["report"])
        return {"have": have, "stale": bool(stale)}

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
                        "inliers": int(getattr(r, "g_inliers", 0) or 0),
                        "box": bool(BOX.match(str(getattr(r, "loc_box", "") or "")))})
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
                    if g in self.sessions:
                        (self.sessions[g].drop if value else self.sessions[g].readd)(key)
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
        joint, nxt = g[0] in self.joint, gi
        if joint:  # the side to place next, which may be this coin's other side
            side = placement.next_side(self.sessions[(g[0], "obv")], self.sessions[(g[0], "rev")], self.coin)
            if side is not None and (g[0], side) in gs:
                nxt = gs.index((g[0], side))
        return {"groups": ["%s, %s" % (t, "obverse" if sd == "obv" else "reverse") for t, sd in gs], "g": gi,
                "joint": joint, "next": nxt,
                "rule": s.rule, "placed": len(s.log), "total": len(s.order), "dies": s.n_dies, "coin": k,
                "label": self.label.get(k, k) if k else None, "url": review._safe_url(self.url.get(k)) if k else None,
                "candidates": s.candidates()[:80],
                "labels": {m: self.label.get(m, m) for c in s.candidates()[:80] for m in c["members"]}}

    def place(self, gi, die, rejected, coin=None):
        """Place the current coin of group gi in die (None: a new die), having said no to the dies in rejected.
        Recorded as decisions too: different from each rejected die's closest coin, same as the chosen die's.
        A coin other than the current one is refused, so a second click on a stale page places nothing."""
        with self.lock:
            gs = self.place_groups()
            if not 0 <= gi < len(gs):
                raise ValueError("no such group")
            g = gs[gi]
            s = self.sessions[g]
            k = s.current()
            cands = {c["die"]: c for c in s.candidates()}
            if k is None or (coin is not None and coin != k):
                raise KeyError("not the current coin")
            if (die is not None and die not in cands) or any(d not in cands or d == die for d in rejected):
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
                        if g in self.sessions:  # the coin leaves or rejoins the coins still to place
                            (self.sessions[g].drop if old else self.sessions[g].readd)(x)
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
        if view in ("b", "d") and r is not None and (r.key_a, r.key_b) == (a, b) and BOX.match(box):
            x0, y0, x1, y1 = (int(v) for v in box.split(","))
            cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 220), 3)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


FILES = {"report": "report.html", "plates": "plates.html", "workbook": "study.xlsx", "folder": "."}


class Updater:
    """Runs the study again with the answers given so far (pipeline.rerun), one run at a time, then reloads it."""

    def __init__(self, study):
        self.study, self.state, self.error, self.lock = study, "idle", None, threading.Lock()

    def start(self, jobs=None):
        with self.lock:
            if self.state == "running":
                return False
            self.state, self.error = "running", None
        threading.Thread(target=self._go, args=(jobs or default_jobs(),), daemon=True).start()
        return True

    def _go(self, jobs):
        from . import pipeline
        try:
            pipeline.rerun(self.study.run_dir, jobs=jobs)
            self.study.reload()
            self.state = "done"
        except Exception as e:  # shown on the page in one sentence; the details go to the terminal
            import traceback
            traceback.print_exc()
            self.error = str(e) if isinstance(e, (ValueError, OSError)) else "%s: %s" % (type(e).__name__, e)
            self.state = "failed"

    def status(self):
        return dict(self.study.files(), update=self.state, error=self.error)


def page():
    """The review page (static/review.html) with the house style and fonts filled in."""
    with open(os.path.join(style.FONT_DIR, os.pardir, "review.html"), encoding="utf-8") as f:
        return f.read().replace("__FONTS__", style.font_faces("/fonts/")).replace("__CSS__", style.css())


FONT_NAMES = {f for _, _, f, _ in style.FONTS}
PAGE = page()


def make_handler(study, token, port, home=None):
    """home: address of the start page that opened this review, linked from the page; None for none."""
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}
    updater = Updater(study)
    home = home if home and re.match(r"^http://127\.0\.0\.1:\d+/$", home) else ""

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
                                 "font-src 'self'; style-src 'unsafe-inline'; script-src 'nonce-%s'; base-uri 'none'; "
                                 "form-action 'none'" % nonce)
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
                    body = PAGE.replace("__TOKEN__", token).replace("__NONCE__", nonce).replace("__HOME__", home)
                    return self._send(200, body, "text/html; charset=utf-8", nonce=nonce)
                if u.path == "/api/files":
                    return self._json(updater.status())
                if u.path == "/favicon.ico":  # browsers ask for it, and a 404 shows as an error in their console
                    return self._send(204, b"", "image/x-icon")
                if len(parts) == 3 and parts[1] == "fonts" and parts[2] in FONT_NAMES:
                    with open(os.path.join(style.FONT_DIR, parts[2]), "rb") as f:
                        return self._send(200, f.read(), "font/woff2")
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
                elif path == "/api/update":
                    updater.start()
                    return self._json(updater.status())
                elif path == "/api/open":
                    what = str(body["what"])
                    if what not in FILES or not os.path.exists(os.path.join(study.run_dir, FILES[what])):
                        raise KeyError("no such file")
                    from . import start
                    start.open_path(os.path.join(study.run_dir, FILES[what]))
                    return self._json({"opened": what})
                elif path == "/api/place":
                    gi = int(body["g"])
                    die = None if body.get("die") is None else int(body["die"])
                    coin = None if body.get("coin") is None else str(body["coin"])
                    study.place(gi, die, [int(d) for d in body.get("rejected", [])][:500], coin)
                    return self._json({"place": study.place_state(gi), "state": study.state()})
                else:
                    return self._send(404, "not found", "text/plain")
            except (ValueError, KeyError, TypeError, IndexError):
                return self._send(400, "bad request", "text/plain")
            return self._json(self._reply())

    return Handler


def server(run_dir, port=8765, cache=None, home=None, **kw):
    """The study and an HTTP server bound to 127.0.0.1 (not started). port=0 picks a free port."""
    study = Study(run_dir, cache, **kw)
    httpd, token = _bind(study, port, home)
    return study, httpd, token


def _bind(study, port, home=None):
    token = secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), None)
    httpd.RequestHandlerClass = make_handler(study, token, httpd.server_address[1], home)
    return httpd, token


def serve(run_dir, port=8765, cache=None, open_browser=False):
    study = Study(run_dir, cache)
    try:
        httpd, _ = _bind(study, port)
    except OSError:  # the port is taken, often by an earlier review still open: take any free port
        httpd, _ = _bind(study, 0)
    url = "http://127.0.0.1:%d/" % httpd.server_address[1]
    print("Review of %s open at %s\nDecisions are saved to %s\nPress Ctrl+C to stop." % (
        study.study, url, study.decisions_path))
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
