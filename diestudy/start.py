"""Start page: `diestudy` alone opens it in the browser.

The page takes a study from a folder of photographs to the review without the command line. You choose the folder,
say whether it holds photographs or catalogue plates, and see what the tool found in it before anything runs. The
study then runs with its progress on the page, and the review opens when the comparisons finish. Earlier studies are
listed to open again.

The server is built like the review's (diestudy.serve). It answers on 127.0.0.1 only, to requests whose Host header
names it, and every /api/ request must carry the page's token. It lists folder names and counts images; it reads no
file outside the folder chosen.
"""
import collections
import csv
import datetime
import json
import os
import secrets
import shutil
import string
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__, intake, style

SMALL_SET, SHORTLIST_K = 250, 80  # as diestudy.ranking and diestudy.pipeline: every pair up to 250 coins


# earlier studies
def config_dir():
    return os.environ.get("DIESTUDY_CONFIG") or os.path.join(os.path.expanduser("~"), ".diestudy")


def answers(path):
    """Decisions and unreadable coins in a decisions.json; 0 when it cannot be read."""
    try:
        d = json.load(open(path))
        return len(d.get("decisions", [])) + len(d.get("unreadable", []))
    except (OSError, ValueError, AttributeError):
        return 0


def remember(out, photos):
    """Put a study at the top of the list of earlier studies (config_dir()/studies.json, 50 at most)."""
    path = os.path.join(config_dir(), "studies.json")
    out = os.path.abspath(out)
    try:
        items = [s for s in json.load(open(path)) if isinstance(s, dict) and s.get("out") != out]
    except (OSError, ValueError, TypeError):
        items = []
    items.insert(0, {"out": out, "photos": os.path.abspath(photos) if photos else None,
                     "time": datetime.datetime.now().isoformat(timespec="seconds")})
    try:
        os.makedirs(config_dir(), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(items[:50], f, indent=1)
        os.replace(tmp, path)
    except OSError:  # the list is a convenience: a read-only home never stops a study
        pass


def studies():
    """Earlier studies still on disk, newest first: folder, name, coins, answers, last run."""
    try:
        items = json.load(open(os.path.join(config_dir(), "studies.json")))
    except (OSError, ValueError):
        return []
    out = []
    for s in items if isinstance(items, list) else []:
        d = s.get("out") if isinstance(s, dict) else None
        if not d or not os.path.exists(os.path.join(d, "pairs.csv")):
            continue
        try:
            info = json.load(open(os.path.join(d, "run.json")))
        except (OSError, ValueError):
            info = {}
        out.append({"out": d, "photos": s.get("photos"), "study": str(info.get("study") or os.path.basename(d)),
                    "images": info.get("images"), "answers": answers(os.path.join(d, "decisions.json")),
                    "time": str(s.get("time", ""))[:16].replace("T", " ")})
    return out


# folders
def places():
    home = os.path.expanduser("~")
    out = [{"name": "Home", "path": home}]
    out += [{"name": n, "path": os.path.join(home, n)} for n in ("Desktop", "Documents", "Pictures", "Downloads")
            if os.path.isdir(os.path.join(home, n))]
    if os.name == "nt":
        out += [{"name": d + ":", "path": d + ":\\"} for d in string.ascii_uppercase if os.path.isdir(d + ":\\")]
    elif sys.platform == "darwin" and os.path.isdir("/Volumes"):
        out += [{"name": v, "path": os.path.join("/Volumes", v)} for v in sorted(os.listdir("/Volumes"))
                if not v.startswith(".") and os.path.isdir(os.path.join("/Volumes", v))]
    return out


def count_images(folder, depth=2, limit=4000):
    """(images, capped): image files in folder and its subfolders down to depth, giving up after limit entries."""
    n, seen, stack = 0, 0, [(folder, 0)]
    while stack:
        f, d = stack.pop()
        try:
            it = os.scandir(f)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > limit:
                    return n, True
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        if d < depth:
                            stack.append((e.path, d + 1))
                    elif os.path.splitext(e.name)[1].lower() in intake.IMAGE_EXT:
                        n += 1
                except OSError:
                    continue
    return n, False


def listing(path=None):
    """A folder for the chooser: its subfolders with the images in each, and its own images."""
    path = os.path.abspath(os.path.expanduser(path or "~"))
    if not os.path.isdir(path):
        raise ValueError("no such folder")
    subs = []
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name.lower())
    except OSError:
        entries = []
    for e in entries:
        try:
            if e.name.startswith(".") or not e.is_dir():
                continue
        except OSError:
            continue
        n, capped = count_images(e.path, depth=1, limit=1500)
        subs.append({"name": e.name, "path": e.path, "images": n, "more": capped})
    n, capped = count_images(path)
    parent = os.path.dirname(path)
    return {"path": path, "name": os.path.basename(path) or path, "parent": parent if parent != path else None,
            "folders": subs[:400], "images": n, "more": capped, "places": places()}


def default_out(folder):
    return folder.rstrip("/\\") + "_study"


EXAMPLE = "Made-up coins"
_example_lock = threading.Lock()


def example(root=None, n_types=2, seed=0):
    """A folder of made-up coin photographs to try the tool on before using one's own (diestudy.synth): two types,
    each in its own subfolder, every file named as the start page asks. Its answer key, each file's true die, is
    written beside it, outside the folder the study reads. Written once, in the settings folder, and left as it is
    after. Returns (folder, {type: number of true dies})."""
    folder = os.path.join(root or config_dir(), EXAMPLE)
    key = folder + " key.csv"
    with _example_lock:
        if not (count_images(folder)[0] and os.path.exists(key)):
            from . import prep, synth
            part = folder + ".part"
            shutil.rmtree(part, ignore_errors=True)
            rows = []
            for i, it in enumerate(synth.make_study(n_types=n_types, seed=seed)):
                typ = "Type " + string.ascii_uppercase[int(it["type"][1:])]
                os.makedirs(os.path.join(part, typ), exist_ok=True)
                name = "coin_%03d_obv.jpg" % (i + 1)
                prep.save_image(os.path.join(part, typ, name), it["image"])
                rows.append((typ + "/" + name, typ, "die %d" % (int(it["die"].split("-D")[1]) + 1)))
            if os.path.isdir(folder):  # left without images or key: only this function writes here
                shutil.rmtree(folder)
            os.replace(part, folder)
            with open(key, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["file", "type", "true_die"])
                w.writerows(rows)
        with open(key, newline="", encoding="utf-8") as f:
            dies = collections.defaultdict(set)
            for r in csv.DictReader(f):
                dies[r["type"]].add(r["true_die"])
    return folder, {t: len(d) for t, d in sorted(dies.items())}


def preview(folder, prints=False, reverse_first=False):
    """What a study of folder would hold, before anything is written: types, coins, sides, comparisons, and the files
    it would leave out with the reason."""
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise ValueError("no such folder")
    m, problems = intake.scan(folder, None, reverse_first=reverse_first, profile="print" if prints else "photo",
                              write=False)
    types, comparisons = [], 0
    if len(m):
        for t, g in m.groupby("type"):
            obv, rev = int((g.side == "obv").sum()), int((g.side == "rev").sum())
            types.append({"type": str(t), "coins": int(g.coin.nunique()), "obv": obv, "rev": rev})
            for n in (obv, rev):
                comparisons += n * (n - 1) // 2 if n <= SMALL_SET else n * SHORTLIST_K
    out = default_out(folder)
    return {"folder": folder, "name": os.path.basename(folder), "coins": int(m.coin.nunique()) if len(m) else 0,
            "images": int(len(m)), "types": types, "comparisons": comparisons,
            "split": int(m.source_image.notna().sum()) // 2 if len(m) else 0,
            "problems": [[os.path.relpath(p, folder), why] for p, why in problems[:200]], "n_problems": len(problems),
            "out": out, "earlier": answers(os.path.join(out, "decisions.json"))
            if os.path.exists(os.path.join(out, "pairs.csv")) else None}


# opening files and folders with the computer's own programs
def open_path(path):
    """Open a file or folder with its usual program: the browser for a page, Excel for a workbook, the file manager
    for a folder."""
    path = os.path.abspath(path)
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif os.name == "nt":
        os.startfile(path)  # noqa: S606 (a path inside the study folder, never from the page)
    else:
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def desktop():
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buf) == 0:  # CSIDL_DESKTOPDIRECTORY
            return buf.value
    return os.path.join(os.path.expanduser("~"), "Desktop")


def shortcut(folder=None, program=None, platform=None):
    """Write a 'Die study' icon to the desktop (or folder) that opens the start page. Returns its path."""
    folder = folder or desktop()
    platform = platform or ("windows" if os.name == "nt" else "mac" if sys.platform == "darwin" else "linux")
    run_by = os.path.abspath(sys.argv[0])  # the diestudy that runs this command, else the first on the PATH
    program = program or (run_by if os.path.basename(run_by).lower().startswith("diestudy") else
                          shutil.which("diestudy") or run_by)
    os.makedirs(folder, exist_ok=True)
    if platform == "windows":
        path = os.path.join(folder, "Die study.bat")
        body = '@echo off\r\ntitle diestudy\r\n"%s"\r\n' % program
    elif platform == "mac":
        path = os.path.join(folder, "Die study.command")
        body = "#!/bin/sh\n# Opens diestudy in the browser. Close this window to stop it.\nexec '%s'\n" % \
            program.replace("'", "'\\''")
    else:
        path = os.path.join(folder, "diestudy.desktop")
        body = ("[Desktop Entry]\nType=Application\nName=Die study\nComment=Die studies of hand-struck coins\n"
                "Exec=\"%s\"\nTerminal=true\nCategories=Science;Graphics;\n" % program)
    with open(path, "w", newline="") as f:
        f.write(body)
    if platform != "windows":
        os.chmod(path, 0o755)
    return path


# the run
class Tee:
    """Writes to a stream and keeps the last lines for the page."""

    def __init__(self, stream, lines):
        self.stream, self.lines, self.buf = stream, lines, ""

    def write(self, s):
        self.stream.write(s)
        self.buf += s
        *done, self.buf = self.buf.split("\n")
        self.lines.extend(x for x in done if x.strip())
        return len(s)

    def flush(self):
        self.stream.flush()


class Job:
    """One study at a time, run in a thread as `diestudy study FOLDER --no-review` would run it."""
    extra = []  # further options for every run (the tests add --no-xfeat)

    def __init__(self):
        self.lock = threading.Lock()
        self.state, self.out, self.error, self.folder = "idle", None, None, None
        self.lines = collections.deque(maxlen=300)

    def start(self, folder, prints=False, reverse_first=False, net=False, model=None, jobs=None):
        folder = os.path.abspath(folder)
        if not os.path.isdir(folder):
            raise ValueError("no such folder")
        argv = ["study", folder, "--no-review"] + (["--prints"] if prints else []) + \
            (["--reverse-first"] if reverse_first else []) + (["--net"] if net else []) + \
            (["--model", model] if model in ("greek",) else []) + (["--jobs", str(int(jobs))] if jobs else []) + \
            list(self.extra)
        with self.lock:
            if self.state == "running":
                return False
            self.state, self.out, self.error, self.folder = "running", None, None, folder
            self.lines.clear()
        threading.Thread(target=self._go, args=(argv,), daemon=True).start()
        return True

    def _go(self, argv):
        from . import cli
        old = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(old[0], self.lines), Tee(old[1], self.lines)
        try:
            self.out = cli._study(cli._parser().parse_args(argv))
            self.state = "done"
        except Exception as e:  # one sentence on the page; the details in the terminal
            import traceback
            traceback.print_exc(file=old[1])
            self.error = str(e) if isinstance(e, (ValueError, OSError)) else "%s: %s" % (type(e).__name__, e)
            self.state = "failed"
        finally:
            sys.stdout, sys.stderr = old

    def status(self):
        return {"state": self.state, "out": self.out, "error": self.error, "folder": self.folder,
                "lines": list(self.lines)[-14:]}


# the server
def page():
    with open(os.path.join(style.FONT_DIR, os.pardir, "start.html"), encoding="utf-8") as f:
        return f.read().replace("__FONTS__", style.font_faces("/fonts/")).replace("__CSS__", style.css()) \
            .replace("__VERSION__", __version__)


FONT_NAMES = {f for _, _, f, _ in style.FONTS}
PAGE = page()


class Reviews:
    """Review servers started from the start page, one per study folder, each on its own free port."""

    def __init__(self, home):
        self.home, self.open, self.lock = home, {}, threading.Lock()

    def url(self, out):
        from . import serve
        out = os.path.abspath(out)
        if not (os.path.exists(os.path.join(out, "pairs.csv")) and os.path.exists(os.path.join(out, "dies.csv"))):
            raise ValueError("not a study folder")
        with self.lock:
            if out not in self.open:
                _, httpd, _ = serve.server(out, port=0, home=self.home)
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                self.open[out] = (httpd, "http://127.0.0.1:%d/" % httpd.server_address[1])
            return self.open[out][1]

    def close(self):
        for httpd, _ in self.open.values():
            httpd.shutdown()
            httpd.server_close()


def make_handler(token, port, job, reviews):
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
                self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; font-src 'self'; "
                                 "style-src 'unsafe-inline'; script-src 'nonce-%s'; base-uri 'none'; "
                                 "form-action 'none'" % nonce)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj), "application/json")

        def _allowed(self):
            return self.headers.get("Host", "") in hosts

        def _token(self):
            return secrets.compare_digest(self.headers.get("X-Token", ""), token)

        def do_GET(self):
            if not self._allowed():
                return self._send(403, "forbidden", "text/plain")
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            parts = u.path.split("/")
            if u.path == "/":
                nonce = secrets.token_urlsafe(12)
                body = PAGE.replace("__TOKEN__", token).replace("__NONCE__", nonce)
                return self._send(200, body, "text/html; charset=utf-8", nonce=nonce)
            if u.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if len(parts) == 3 and parts[1] == "fonts" and parts[2] in FONT_NAMES:
                with open(os.path.join(style.FONT_DIR, parts[2]), "rb") as f:
                    return self._send(200, f.read(), "font/woff2")
            if not u.path.startswith("/api/"):
                return self._send(404, "not found", "text/plain")
            if not self._token():
                return self._send(403, "forbidden", "text/plain")
            try:
                if u.path == "/api/folders":
                    return self._json(listing(q.get("path")))
                if u.path == "/api/preview":
                    return self._json(preview(q["path"], q.get("prints") == "1", q.get("reverse_first") == "1"))
                if u.path == "/api/run":
                    return self._json(job.status())
                if u.path == "/api/studies":
                    return self._json({"studies": studies()})
            except (ValueError, KeyError) as e:
                return self._json({"error": str(e)}, 400)
            return self._send(404, "not found", "text/plain")

        def do_POST(self):
            if not self._allowed() or not self._token():
                return self._send(403, "forbidden", "text/plain")
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._send(415, "json only", "text/plain")
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 8192:
                return self._send(413, "too large", "text/plain")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/run":
                    started = job.start(str(body["path"]), bool(body.get("prints")), bool(body.get("reverse_first")),
                                        bool(body.get("net")), body.get("model"))
                    return self._json(dict(job.status(), started=started))
                if path == "/api/review":
                    return self._json({"url": reviews.url(str(body["out"]))})
                if path == "/api/example":
                    folder, dies = example()
                    return self._json({"path": folder, "dies": dies})
                if path == "/api/open":
                    out = os.path.abspath(str(body["out"]))
                    if out not in {s["out"] for s in studies()}:
                        raise ValueError("not a study folder")
                    open_path(out)
                    return self._json({"opened": out})
            except (ValueError, KeyError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
            return self._send(404, "not found", "text/plain")

    return Handler


def server(port=8764):
    """The start page's HTTP server bound to 127.0.0.1 (not started), its token, job and review list. port=0 picks a
    free port."""
    token = secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), None)
    real = httpd.server_address[1]
    job, reviews = Job(), Reviews("http://127.0.0.1:%d/" % real)
    httpd.RequestHandlerClass = make_handler(token, real, job, reviews)
    return httpd, token, job, reviews


def serve(port=8764, open_browser=True, folder=None):
    """folder: open the page with this folder chosen and checked."""
    if folder and not os.path.isdir(folder):
        raise ValueError("Cannot find the folder %s." % folder)
    try:
        httpd, _, _, reviews = server(port)
    except OSError:  # the port is taken, often by a start page still open: take any free port
        httpd, _, _, reviews = server(0)
    url = "http://127.0.0.1:%d/" % httpd.server_address[1]
    if folder:
        from urllib.parse import quote
        url += "?folder=" + quote(os.path.abspath(folder))
    print("diestudy is open at %s\nKeep this window open while you work. Close it, or press Ctrl+C, to stop." % url)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        reviews.close()
        httpd.server_close()
