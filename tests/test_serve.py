"""Live review server: answers change dies and questions; foreign hosts, missing tokens and unknown images are
refused."""
import http.client
import itertools
import json
import os
import re
import socket
import threading

import cv2
import numpy as np
import pandas as pd
import pytest

from diestudy import batch, serve, synth


@pytest.fixture()
def run_dir(tmp_path):
    rng = np.random.default_rng(0)
    typ = synth.make_type(rng)
    dies = [synth.make_die(typ, rng) for _ in range(4)]
    coins = [(d, i) for d, n in zip(range(4), (3, 3, 1, 1)) for i in range(n)]
    paths = []
    for d, i in coins:
        p = str(tmp_path / ("c%d_%d.png" % (d, i)))
        cv2.imwrite(p, synth.photograph(synth.strike(dies[d], rng, wear=0.2), rng, out_size=300))
        paths.append(p)
    cache = str(tmp_path / "cache")
    keys, errors = batch.prepare_all(paths, cache)
    assert not errors
    ks = [keys[p] for p in paths]
    die = dict(zip(ks, [d for d, _ in coins]))
    rows = []
    for a, b in itertools.combinations(ks, 2):
        p = 0.9 if die[a] == die[b] else 0.05
        rows.append({"key_a": a, "key_b": b, "p": p, "M": "1,0,0,0,1,0", "align": "identity", "g_inliers": 10,
                     "type": "T", "side": "obv", "loc_box": ""})
    pairs = pd.DataFrame(rows)
    d0, d1 = [k for k in ks if die[k] == 0], [k for k in ks if die[k] == 1]
    pairs.loc[(pairs.key_a == d0[0]) & (pairs.key_b == d1[0]), "p"] = 0.45  # a possible merge of dies 0 and 1
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    pd.DataFrame({"key": ks, "coin": ["coin%d" % i for i in range(len(ks))], "side": "obv", "type": "T",
                  "label": ["coin %d" % i for i in range(len(ks))]}).to_csv(tmp_path / "dies.csv", index=False)
    json.dump({"study": "test study", "threshold": 0.5, "linkage": "average"}, open(tmp_path / "run.json", "w"))
    return str(tmp_path), cache, ks, die


@pytest.fixture()
def live(run_dir):
    path, cache, ks, die = run_dir
    study, httpd, token = serve.server(path, port=0, cache=cache)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield study, httpd.server_address[1], token, ks, die, path
    httpd.shutdown()
    httpd.server_close()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Host": "127.0.0.1:%d" % port}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    return r.status, r.read()


def test_answers_change_dies_and_are_saved(live):
    study, port, token, ks, die, path = live
    status, page = _req(port, "GET", "/")
    assert status == 200 and re.search(r'TOKEN = "([^"]+)"', page.decode()).group(1) == token
    status, body = _req(port, "GET", "/api/next")
    q = json.loads(body)["next"][0]
    assert q["why"] == "Are these two dies one?" and len(q["die_a"]) == 3 and len(q["die_b"]) == 3
    dies_before = json.loads(body)["state"]["groups"][0]["dies"]
    status, body = _req(port, "POST", "/api/answer", {"a": q["a"], "b": q["b"], "decision": "same"},
                        {"X-Token": token})
    assert status == 200
    assert study.die_of()[q["a"]] == study.die_of()[q["b"]]
    assert json.loads(body)["state"]["groups"][0]["dies"] == dies_before - 1
    saved = json.load(open(os.path.join(path, "decisions.json")))
    assert saved["decisions"] == [{"a": min(q["a"], q["b"]), "b": max(q["a"], q["b"]), "decision": "same"}]
    status, body = _req(port, "POST", "/api/undo", {}, {"X-Token": token})
    assert json.loads(body)["state"]["groups"][0]["dies"] == dies_before
    assert json.load(open(os.path.join(path, "decisions.json")))["decisions"] == []


def test_a_question_says_when_its_aligned_coin_carries_the_red_box(run_dir):
    """The question's box flag, which adds the red box sentence on the page, follows the pair's loc_box, as the box
    drawn on coin B does. Control: the same question without a loc_box has no flag."""
    path, cache, ks, die = run_dir
    q = serve.Study(path, cache).questions()[0]
    assert q["box"] is False
    pairs = pd.read_csv(os.path.join(path, "pairs.csv"), keep_default_na=False)
    pairs.loc[(pairs.key_a == q["a"]) & (pairs.key_b == q["b"]), "loc_box"] = "20,30,80,90"
    pairs.to_csv(os.path.join(path, "pairs.csv"), index=False)
    q2 = serve.Study(path, cache).questions()[0]
    assert (q2["a"], q2["b"], q2["box"]) == (q["a"], q["b"], True)


def test_unreadable_coin_leaves_the_count(live):
    study, port, token, ks, die, path = live
    lone = [k for k in ks if die[k] == 3][0]
    _, body = _req(port, "GET", "/api/state")
    before = json.loads(body)["groups"][0]
    _, body = _req(port, "POST", "/api/unreadable", {"key": lone}, {"X-Token": token})
    after = json.loads(body)["state"]["groups"][0]
    assert after["coins"] == before["coins"] - 1 and after["dies"] == before["dies"] - 1
    assert json.load(open(os.path.join(path, "decisions.json")))["unreadable"] == [lone]


def test_images_are_served_for_study_coins_only(live):
    study, port, token, ks, die, path = live
    status, img = _req(port, "GET", "/img/%s.jpg" % ks[0])
    assert status == 200 and img[:2] == b"\xff\xd8"
    status, img = _req(port, "GET", "/pair/%s/%s/d.jpg" % (ks[0], ks[1]))
    assert status == 200 and img[:2] == b"\xff\xd8"
    assert _req(port, "GET", "/img/%s.jpg" % ("0" * 16))[0] == 404
    assert _req(port, "GET", "/img/../../etc/passwd")[0] == 404
    assert _req(port, "GET", "/pair/%s/%s/x.jpg" % (ks[0], ks[1]))[0] == 404


def test_foreign_hosts_and_missing_tokens_are_refused(live):
    study, port, token, ks, die, path = live
    assert _req(port, "GET", "/api/state", headers={"Host": "evil.example:%d" % port})[0] == 403
    body = {"a": ks[0], "b": ks[1], "decision": "same"}
    assert _req(port, "POST", "/api/answer", body)[0] == 403
    assert _req(port, "POST", "/api/answer", body, {"X-Token": "wrong"})[0] == 403
    assert _req(port, "POST", "/api/answer", body, {"X-Token": token, "Content-Type": "text/plain"})[0] == 415
    assert _req(port, "POST", "/api/answer", {"a": ks[0], "b": "f" * 16, "decision": "same"},
                {"X-Token": token})[0] == 400
    big = {"a": ks[0], "b": ks[1], "decision": "same", "pad": "x" * 5000}
    assert _req(port, "POST", "/api/answer", big, {"X-Token": token})[0] == 413
    assert not os.path.exists(os.path.join(path, "decisions.json"))


def test_dies_view_and_decisions_on_pairs_the_run_did_not_score(run_dir):
    path, cache, ks, die = run_dir
    pairs = pd.read_csv(os.path.join(path, "pairs.csv"))
    a, b = [k for k in ks if die[k] == 0][1], [k for k in ks if die[k] == 1][1]
    pairs = pairs[~(((pairs.key_a == a) & (pairs.key_b == b)) | ((pairs.key_a == b) & (pairs.key_b == a)))]
    pairs.to_csv(os.path.join(path, "pairs.csv"), index=False)  # a large study scores a shortlist only
    study, httpd, token = serve.server(path, port=0, cache=cache)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        status, body = _req(port, "GET", "/api/dies?g=0")
        r = json.loads(body)
        assert status == 200 and r["groups"] == ["T, obverse"] and sum(len(d) for d in r["dies"]) == len(ks)
        assert _req(port, "GET", "/api/dies?g=5")[0] == 400
        status, img = _req(port, "GET", "/pair/%s/%s/b.jpg" % (a, b))  # aligned on request
        assert status == 200 and img[:2] == b"\xff\xd8"
        status, body = _req(port, "POST", "/api/answer", {"a": a, "b": b, "decision": "same"}, {"X-Token": token})
        assert status == 200 and study.die_of()[a] == study.die_of()[b]
    finally:
        httpd.shutdown()
        httpd.server_close()


def _opened_port(run_dir, port, monkeypatch, capsys):
    """The port serve() opens when asked for port, read from the address it prints."""
    path, cache, ks, die = run_dir

    def stop(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(serve.ThreadingHTTPServer, "serve_forever", stop)
    serve.serve(path, port=port, cache=cache)
    return int(re.search(r"127\.0\.0\.1:(\d+)/", capsys.readouterr().out).group(1))


def test_review_takes_a_free_port_when_the_asked_one_is_taken(run_dir, monkeypatch, capsys):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    free = s.getsockname()[1]
    s.close()
    assert _opened_port(run_dir, free, monkeypatch, capsys) == free  # control: a free port is kept
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    taken = s.getsockname()[1]
    try:
        opened = _opened_port(run_dir, taken, monkeypatch, capsys)
    finally:
        s.close()
    assert opened not in (taken, 0)
