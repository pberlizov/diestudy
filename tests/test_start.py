"""The practitioner's path without the command line: diestudy alone opens the start page; the page lists folders and
checks one without writing to it, runs the study and opens its review; the review updates the report with the answers
and opens the result files; a second study command and a rerun from another folder use the earlier answers; --prints
reaches a manifest CSV; the networks download on first use; the desktop icon starts diestudy; --ranking top3_diffused
is saved and kept by a rerun."""
import http.client
import json
import os
import re
import subprocess
import threading
import time
from urllib.parse import quote

import cv2
import numpy as np
import pandas as pd
import pytest

from diestudy import cli, pipeline, placement, start, synth, weights

needs_models = pytest.mark.skipif(not os.path.exists(pipeline.default_models(False)["photo"]),
                                  reason="shipped models not built")


def _folder(root, types=2, dies=3, coins=3, seed=5):
    rng = np.random.default_rng(seed)
    for t in range(types):
        typ = synth.make_type(rng)
        (root / ("Type%d" % t)).mkdir(parents=True)
        for d in range(dies):
            die = synth.make_die(typ, rng)
            for c in range(coins):
                cv2.imwrite(str(root / ("Type%d" % t) / ("T%d_d%d_c%d_obv.jpg" % (t, d, c))),
                            synth.photograph(synth.strike(die, rng), rng))
    return root


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("DIESTUDY_CONFIG", str(tmp_path / "config"))


def _req(port, method, path, body=None, token=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    h = {"Host": host or "127.0.0.1:%d" % port}
    if token:
        h["X-Token"] = token
    data = None
    if body is not None:
        data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    return r.status, r.read()


def _wait(get, done, timeout=900):
    t0 = time.time()
    while True:
        v = get()
        if done(v) or time.time() - t0 > timeout:
            return v
        time.sleep(0.5)


@pytest.fixture()
def page():
    httpd, token, job, reviews = start.server(port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], token, job
    reviews.close()
    httpd.shutdown()
    httpd.server_close()


def test_diestudy_alone_opens_the_start_page(monkeypatch):
    seen = []
    monkeypatch.setattr(start, "serve", lambda **kw: seen.append(kw))
    cli.main([])
    cli.main(["start", "photos", "--no-browser", "--port", "9999"])
    assert seen == [{"port": 8764, "open_browser": True, "folder": None},
                    {"port": 9999, "open_browser": False, "folder": "photos"}]


def test_folders_are_listed_with_their_images_and_checked_without_writing(tmp_path):
    root = _folder(tmp_path / "Maroneia", dies=2, coins=2)
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "empty").mkdir()
    rng = np.random.default_rng(1)

    def coin(size):
        return synth.photograph(synth.strike(synth.make_die(synth.make_type(rng), rng), rng, wear=0.2), rng,
                                out_size=size, dark_bg=False)
    canvas = np.full((300, 640), 225, np.uint8)  # a sale photograph of both sides, as in test_intake
    canvas[10:290, 0:280] = coin(280)
    canvas[40:260, 400:620] = coin(220)
    cv2.imwrite(str(root / "Type0" / "lot 7.png"), canvas)
    cv2.imwrite(str(root / "Type0" / "mystery.png"), coin(300))  # one coin, no side in the name
    f = start.listing(str(tmp_path))
    assert {x["name"]: x["images"] for x in f["folders"]} == {"Maroneia": 10, "empty": 0}
    assert f["images"] == 10 and f["path"] == str(tmp_path)
    before = sorted(root.rglob("*"))
    p = start.preview(str(root))
    assert sorted(root.rglob("*")) == before and not os.path.exists(start.default_out(str(root)))  # nothing written
    assert (p["coins"], p["images"], p["split"]) == (9, 10, 1)
    assert [(t["type"], t["coins"], t["obv"], t["rev"]) for t in p["types"]] == [("Type0", 5, 5, 1), ("Type1", 4, 4, 0)]
    assert p["n_problems"] == 1 and p["problems"][0][0] == os.path.join("Type0", "mystery.png")
    assert p["comparisons"] == 10 + 0 + 6 and p["earlier"] is None


def test_start_page_refuses_foreign_hosts_and_calls_without_its_token(page, tmp_path):
    port, token, _ = page
    s, body = _req(port, "GET", "/")
    assert s == 200 and token.encode() in body and b"__" not in body
    assert _req(port, "GET", "/", host="evil.example:%d" % port)[0] == 403
    assert _req(port, "GET", "/api/folders")[0] == 403
    assert _req(port, "GET", "/api/folders", token="wrong")[0] == 403
    s, body = _req(port, "GET", "/api/folders?path=" + quote(str(tmp_path)), token=token)
    assert s == 200 and json.loads(body)["path"] == str(tmp_path)
    assert _req(port, "POST", "/api/run", {"path": str(tmp_path)})[0] == 403
    assert _req(port, "POST", "/api/open", {"out": str(tmp_path)}, token=token)[0] == 400  # not a listed study
    assert _req(port, "POST", "/api/review", {"out": str(tmp_path)}, token=token)[0] == 400


def test_a_run_that_cannot_start_says_why_on_the_page(page, tmp_path):
    port, token, _ = page
    (tmp_path / "empty").mkdir()
    assert _req(port, "POST", "/api/run", {"path": str(tmp_path / "empty")}, token=token)[0] == 200
    st = _wait(lambda: json.loads(_req(port, "GET", "/api/run", token=token)[1]), lambda s: s["state"] != "running")
    assert st["state"] == "failed" and st["error"].startswith("No photographs in")


def test_made_up_coins_are_written_once_beside_their_answer_key(page, tmp_path):
    """The start page's Try made-up coins: a folder of two types that the check reads in full, its answer key beside
    it (not in the folder the study reads), the same folder again on a second press. Control: the key's dies are
    synth.make_study's."""
    port, token, _ = page
    assert _req(port, "POST", "/api/example", {})[0] == 403
    s, body = _req(port, "POST", "/api/example", {}, token=token)
    r = json.loads(body)
    assert s == 200 and r["path"] == os.path.join(start.config_dir(), start.EXAMPLE)
    made = synth.make_study(n_types=2, seed=0)
    want = {"Type " + "AB"[int(t[1:])]: len({it["die"] for it in made if it["type"] == t}) for t in ("T0", "T1")}
    assert r["dies"] == want and min(want.values()) > 1
    p = start.preview(r["path"])
    assert (p["images"], p["n_problems"], [t["type"] for t in p["types"]]) == (len(made), 0, ["Type A", "Type B"])
    key = pd.read_csv(r["path"] + " key.csv")
    assert len(key) == len(made) and key.groupby("type").true_die.nunique().to_dict() == want
    assert all(os.path.exists(os.path.join(r["path"], f)) for f in key.file)
    stamp = os.path.getmtime(os.path.join(r["path"], key.file[0]))
    assert json.loads(_req(port, "POST", "/api/example", {}, token=token)[1]) == r  # a second press: the same folder
    assert os.path.getmtime(os.path.join(r["path"], key.file[0])) == stamp


@needs_models
def test_the_page_runs_a_study_opens_its_review_and_updates_the_report(page, tmp_path, monkeypatch):
    port, token, _ = page
    monkeypatch.setattr(start.Job, "extra", ["--no-xfeat", "--jobs", "2"])
    root = _folder(tmp_path / "Maroneia")
    s, body = _req(port, "POST", "/api/run", {"path": str(root)}, token=token)
    assert s == 200 and json.loads(body)["started"] is True
    assert json.loads(_req(port, "POST", "/api/run", {"path": str(root)}, token=token)[1])["started"] is False
    st = _wait(lambda: json.loads(_req(port, "GET", "/api/run", token=token)[1]), lambda s: s["state"] != "running")
    assert st["state"] == "done", st
    out = st["out"]
    assert out == str(root) + "_study" and any(line.startswith("Report:") for line in st["lines"])
    studies = json.loads(_req(port, "GET", "/api/studies", token=token)[1])["studies"]
    assert [(s["out"], s["study"], s["images"], s["answers"]) for s in studies] == [(out, "Maroneia", 18, 0)]

    url = json.loads(_req(port, "POST", "/api/review", {"out": out}, token=token)[1])["url"]
    assert json.loads(_req(port, "POST", "/api/review", {"out": out}, token=token)[1])["url"] == url  # one server
    rport = int(re.match(r"^http://127\.0\.0\.1:(\d+)/$", url).group(1))
    html = _req(rport, "GET", "/")[1].decode()
    assert 'const HOME = "http://127.0.0.1:%d/"' % port in html and "__" not in html
    rtoken = re.search(r'const TOKEN = "([^"]+)"', html).group(1)
    f = json.loads(_req(rport, "GET", "/api/files")[1])
    assert f["have"] == {"report": True, "plates": True, "workbook": True, "folder": True}
    assert not f["stale"] and f["update"] == "idle"

    dies = json.loads(_req(rport, "GET", "/api/dies?g=0")[1])["dies"]
    a, b = dies[0][0], dies[1][0]
    assert _req(rport, "POST", "/api/answer", {"a": a, "b": b, "decision": "same"}, token=rtoken)[0] == 200
    assert json.loads(_req(rport, "GET", "/api/files")[1])["stale"] is True
    report = os.path.join(out, "report.html")
    before = os.path.getmtime(report)
    assert _req(rport, "POST", "/api/update", {})[0] == 403  # a change needs the page's token
    assert _req(rport, "POST", "/api/update", {}, token=rtoken)[0] == 200
    f = _wait(lambda: json.loads(_req(rport, "GET", "/api/files")[1]), lambda f: f["update"] != "running")
    assert f["update"] == "done" and f["stale"] is False, f
    info = json.load(open(os.path.join(out, "run.json")))
    assert info["decisions"] == 1 and info["pairs_new"] == 0 and os.path.getmtime(report) > before
    coins = pd.read_csv(os.path.join(out, "dies.csv")).set_index("key")
    assert coins.loc[a, "die"] == coins.loc[b, "die"]  # the answer is in the results
    assert json.loads(_req(rport, "GET", "/api/state")[1])["decided"] == 1  # and the page kept it after reloading

    opened = []
    monkeypatch.setattr(start, "open_path", opened.append)
    assert _req(rport, "POST", "/api/open", {"what": "report"}, token=rtoken)[0] == 200
    assert _req(rport, "POST", "/api/open", {"what": "../../etc/passwd"}, token=rtoken)[0] == 400
    assert _req(rport, "POST", "/api/open", {"what": "folder"})[0] == 403
    assert opened == [report]


@needs_models
def test_a_second_study_command_and_a_rerun_elsewhere_use_the_earlier_answers(tmp_path, capsys, monkeypatch):
    _folder(tmp_path / "Maroneia")
    monkeypatch.chdir(tmp_path)
    cli.main(["study", "Maroneia", "--no-review", "--no-xfeat", "--jobs", "2"])  # a folder named from here
    out = tmp_path / "Maroneia_study"
    assert all(os.path.isabs(p) for p in pd.read_csv(out / "manifest.csv").image)
    coins = pd.read_csv(out / "dies.csv")
    g = coins[coins.type == coins.type.iloc[0]]
    a = g.key.iloc[0]
    b = g[g.die != g.die.iloc[0]].key.iloc[0]
    json.dump({"study": "Maroneia", "decisions": [{"a": a, "b": b, "decision": "same"}]}, open(out / "decisions.json", "w"))
    capsys.readouterr()
    cli.main(["study", "Maroneia", "--no-review", "--no-xfeat", "--jobs", "2"])
    assert "Using your 1 earlier answer in" in capsys.readouterr().out
    info = json.load(open(out / "run.json"))
    assert (info["decisions"], info["pairs_new"], info["study"]) == (1, 0, "Maroneia")

    # a manifest with paths relative to where it was run, rerun by the review page from another folder
    rel = pd.read_csv(out / "manifest.csv")
    rel["image"] = [os.path.relpath(p, tmp_path) for p in rel.image]
    rel.drop(columns="profile").to_csv(tmp_path / "relative.csv", index=False)
    cli.main(["run", "relative.csv", "rel_study", "--no-xfeat", "--jobs", "2"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    info = pipeline.rerun(str(tmp_path / "rel_study"), jobs=2)
    assert info["images"] == 18 and not info["prep_errors"] and info["pairs_new"] == 0
    # control: without the folder it ran in, the relative paths find nothing from here
    rj = json.load(open(tmp_path / "rel_study" / "run.json"))
    del rj["options"]["cwd"]
    json.dump(rj, open(tmp_path / "rel_study" / "run.json", "w"))
    m = pipeline.load_manifest(rj["options"]["manifest"])
    assert not any(os.path.exists(p) for p in m.image)


def test_a_study_after_a_study_in_another_folder_finds_its_images(tmp_path, monkeypatch):
    """Worker processes are reused within one process and keep the folder they started in. A study named from here,
    run after a study in another folder, wrote its prepared images under the other folder and found none of them
    (0.4.1 on macOS CI)."""
    _folder(tmp_path / "a" / "Other", seed=7)
    _folder(tmp_path / "b" / "Maroneia")
    monkeypatch.chdir(tmp_path / "a")
    cli.main(["study", "Other", "--no-review", "--no-xfeat", "--jobs", "2"])
    monkeypatch.chdir(tmp_path / "b")
    cli.main(["study", "Maroneia", "--no-review", "--no-xfeat", "--jobs", "2"])
    assert len(list((tmp_path / "b" / "Maroneia_study" / "cache").glob("*.npz"))) == 18
    assert not (tmp_path / "a" / "Maroneia_study").exists()


def test_a_study_whose_images_all_fail_says_so(tmp_path):
    rows = []
    for c in ("a", "b"):
        (tmp_path / ("%s_obv.jpg" % c)).write_text("not an image")
        rows.append({"image": str(tmp_path / ("%s_obv.jpg" % c)), "coin": c, "side": "obv", "type": "T"})
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="None of the 2 images could be prepared"):
        pipeline.run(str(tmp_path / "m.csv"), str(tmp_path / "out"), jobs=1, xfeat=False)


@needs_models
def test_prints_reaches_a_manifest_csv(tmp_path):
    root = _folder(tmp_path / "plates", types=1, dies=2, coins=2)
    rows = [{"image": str(p), "coin": p.stem[:-4], "side": "obv", "type": "T"} for p in sorted(root.rglob("*.jpg"))]
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    cli.main(["study", str(tmp_path / "m.csv"), str(tmp_path / "with"), "--prints", "--no-review", "--no-xfeat",
              "--jobs", "2"])
    cli.main(["run", str(tmp_path / "m.csv"), str(tmp_path / "without"), "--no-xfeat", "--jobs", "2"])
    assert set(pd.read_csv(tmp_path / "with" / "manifest.csv").profile) == {"print"}
    assert set(pd.read_csv(tmp_path / "with" / "pairs.csv").pair_profile) == {"print"}
    # control: the same manifest without --prints is read as photographs (what 0.4.0 did even with --prints)
    assert set(pd.read_csv(tmp_path / "without" / "pairs.csv").pair_profile) == {"photo"}
    assert "profile" not in pd.read_csv(tmp_path / "m.csv")  # the file given is left as it was


@needs_models
def test_ranking_top3_diffused_is_saved_with_the_scores_and_kept_by_a_rerun(tmp_path):
    root = _folder(tmp_path / "Abdera", types=1, dies=2, coins=2)
    cli.main(["study", str(root), str(tmp_path / "diffused"), "--ranking", "top3_diffused", "--no-review",
              "--no-xfeat", "--jobs", "2"])
    cli.main(["study", str(root), str(tmp_path / "plain"), "--no-review", "--no-xfeat", "--jobs", "2"])
    rules = lambda out: {v[3] for v in placement.load(str(tmp_path / out)).values()}  # noqa: E731
    assert rules("diffused") == {"top3_diffused"}
    assert rules("plain") == {"top3"}  # control: the default
    pipeline.rerun(str(tmp_path / "diffused"), jobs=2)  # the review page's Update
    assert rules("diffused") == {"top3_diffused"}


def test_networks_download_on_first_use(tmp_path, monkeypatch):
    src = tmp_path / "release"
    src.mkdir()
    data = os.urandom(4096)
    (src / "tiny.pt").write_bytes(data)
    import hashlib
    entry = {"kind": "net", "file": "tiny.pt", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    monkeypatch.setattr(weights, "listed", lambda: [entry])
    monkeypatch.setenv("DIESTUDY_WEIGHTS", str(tmp_path / "home"))
    monkeypatch.setenv("DIESTUDY_WEIGHTS_URL", src.as_uri())
    said = []
    assert weights.ensure(log=said.append) == [os.path.join(weights.home(), "net", "tiny.pt")]
    assert said == ["Downloading the trained networks (0 MB). This happens once."]
    assert weights.ensure(log=said.append) == [] and len(said) == 1  # present and verified: nothing to do
    os.remove(os.path.join(weights.home(), "net", "tiny.pt"))
    monkeypatch.setenv("DIESTUDY_WEIGHTS_URL", (tmp_path / "nowhere").as_uri())
    with pytest.raises(ValueError, match="^Cannot download the trained networks"):
        weights.ensure(log=said.append)


def test_a_run_with_the_networks_fetches_them_first(tmp_path, monkeypatch):
    from diestudy import deep, verify
    rng = np.random.default_rng(2)
    typ = synth.make_type(rng)
    rows = []
    for i in range(3):
        p = str(tmp_path / ("c%d.png" % i))
        cv2.imwrite(p, synth.photograph(synth.strike(synth.make_die(typ, rng), rng), rng, out_size=300))
        rows.append({"image": p, "coin": "c%d" % i, "side": "obv"})
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    called = []
    monkeypatch.setattr(deep, "available", lambda: True)
    monkeypatch.setattr(verify, "available", lambda folder=None: False)
    monkeypatch.setattr(weights, "ensure", lambda log=print: called.append(1) or [])
    with pytest.raises(ValueError, match="missing or changed"):
        pipeline.run(str(tmp_path / "m.csv"), str(tmp_path / "out"), net=True, xfeat=False)
    assert called == [1]


def test_earlier_studies_are_listed_newest_first_while_on_disk(tmp_path):
    for n in ("a", "b"):
        d = tmp_path / n
        d.mkdir()
        (d / "pairs.csv").write_text("key_a,key_b\n")
        json.dump({"study": n.upper(), "images": 4}, open(d / "run.json", "w"))
        start.remember(str(d), None)
    json.dump({"decisions": [{"a": "x", "b": "y", "decision": "same"}], "unreadable": ["z"]},
              open(tmp_path / "a" / "decisions.json", "w"))
    start.remember(str(tmp_path / "a"), None)  # opened again: to the top, listed once
    (tmp_path / "gone").mkdir()
    start.remember(str(tmp_path / "gone"), None)  # no pairs.csv: not a study
    assert [(s["study"], s["answers"]) for s in start.studies()] == [("A", 2), ("B", 0)]


def test_the_desktop_icon_starts_diestudy(tmp_path):
    done = tmp_path / "ran.txt"
    prog = tmp_path / "bin" / "die study's program"
    prog.parent.mkdir()
    prog.write_text("#!/bin/sh\necho started > '%s'\n" % done)
    os.chmod(prog, 0o755)
    mac = start.shortcut(str(tmp_path / "mac"), str(prog), "mac")
    assert os.path.basename(mac) == "Die study.command" and os.access(mac, os.X_OK)
    if os.name != "nt":  # the Mac icon is a shell script, which runs on a Mac or Linux but not on Windows
        subprocess.run([mac], check=True, timeout=30)
        assert done.read_text() == "started\n"
    linux = start.shortcut(str(tmp_path / "linux"), str(prog), "linux")
    text = open(linux).read()
    assert 'Exec="%s"' % prog in text and "Terminal=true" in text
    win = start.shortcut(str(tmp_path / "win"), r"C:\Users\x\.local\bin\diestudy.exe", "windows")
    assert os.path.basename(win) == "Die study.bat"
    assert open(win, newline="").read() == '@echo off\r\ntitle diestudy\r\n"C:\\Users\\x\\.local\\bin\\diestudy.exe"\r\n'
