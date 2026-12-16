"""Trained weights: where they are kept, and fetching them.

The package carries the small models (link models as JSON) and the checksums of the large files: the die embedding
(diestudy.embed, 89 MB) and the two aligned-pair networks (diestudy.verify, 21 MB each). They are listed in
models/embed/embed.json and models/net/nets.json. `diestudy weights fetch` downloads them from the release, checks
each against its checksum and keeps them in the weights folder: DIESTUDY_WEIGHTS if set, else
~/.cache/diestudy/<version>. A file in the package's own models folder (a source checkout) is used first. A file whose
checksum differs is never loaded.

    diestudy weights            what is present and verified
    diestudy weights fetch      download what is missing (about 131 MB)
"""
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request

from . import __version__

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MANIFESTS = {"embed": "embed.json", "net": "nets.json"}
RELEASE_URL = "https://github.com/pberlizov/diestudy/releases/download/v%s/" % __version__


def home():
    return os.environ.get("DIESTUDY_WEIGHTS") or os.path.join(os.path.expanduser("~"), ".cache", "diestudy",
                                                              __version__)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def listed():
    """Every large file the manifests name: dicts with kind, file, sha256, bytes."""
    out = []
    for kind, name in MANIFESTS.items():
        path = os.path.join(MODELS, kind, name)
        if not os.path.exists(path):
            continue
        m = json.load(open(path))
        for f in (m["networks"] if kind == "net" else [m]):
            out.append({"kind": kind, "file": f["file"], "sha256": f["sha256"], "bytes": f.get("bytes")})
    return out


def locate(kind, filename):
    """Path of a weight file: the package's models/<kind>/ first, then the weights folder. None when absent."""
    for folder in (os.path.join(MODELS, kind), os.path.join(home(), kind)):
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    return None


def status():
    """(entry, path or None, verified) for every listed file."""
    out = []
    for e in listed():
        p = locate(e["kind"], e["file"])
        out.append((e, p, bool(p) and sha256(p) == e["sha256"]))
    return out


def fetch(base_url=None, dest=None, kinds=None, log=print):
    """Download every listed file that is missing or wrong into the weights folder, checking each checksum before it
    is kept. base_url: DIESTUDY_WEIGHTS_URL, else the release's. Returns the paths now in place."""
    base = base_url or os.environ.get("DIESTUDY_WEIGHTS_URL") or RELEASE_URL
    base = base if base.endswith("/") else base + "/"
    dest = dest or home()
    got = []
    for e in listed():
        if kinds and e["kind"] not in kinds:
            continue
        have = locate(e["kind"], e["file"])
        if have and sha256(have) == e["sha256"]:
            got.append(have)
            continue
        folder = os.path.join(dest, e["kind"])
        os.makedirs(folder, exist_ok=True)
        url = base + e["file"]
        log("fetching %s (%s MB)" % (url, round((e["bytes"] or 0) / 1e6)))
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=60) as r:
                shutil.copyfileobj(r, f, 1 << 20)
            h = sha256(tmp)
            if h != e["sha256"]:
                raise ValueError("%s: checksum %s, expected %s; not kept" % (url, h[:12], e["sha256"][:12]))
            path = os.path.join(folder, e["file"])
            os.replace(tmp, path)
            got.append(path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return got


def ensure(log=print):
    """Fetch the listed files that are missing or changed, so a first run with the networks needs no separate step.
    A failed download becomes a ValueError with a plain reason. Returns the files fetched now."""
    missing = [e for e, _, ok in status() if not ok]
    if not missing:
        return []
    log("Downloading the trained networks (%d MB). This happens once." % round(sum(e["bytes"] or 0 for e in missing) / 1e6))
    try:
        return fetch(log=lambda *_: None)
    except OSError as e:  # urllib's URLError and HTTPError are OSErrors
        raise ValueError("Cannot download the trained networks (%s). Connect to the internet and start again, or type "
                         "diestudy weights fetch." % (getattr(e, "reason", None) or e))
