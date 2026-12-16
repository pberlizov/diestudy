"""The measured review in the tool: placement scores of a run (diestudy.placement), a reviewer session that asks the
questions diestudy.ranking.simulate counts, and the review server's Place view."""
import json
import os
import threading

import numpy as np
import pandas as pd
import pytest

from diestudy import placement, ranking, serve
from test_ranking import hard_small_study, obverse_dies, plateau_study, study
from test_serve import _req, run_dir  # noqa: F401  (fixture)


def truthful_review(session, true_die):
    """A reviewer who knows each coin's die and follows the Place view: answers 'not this die' down the ranked list,
    starting a new die when the coin's die is not there. Returns questions answered (dies looked at)."""
    made, asked = {}, 0
    while session.current() is not None:
        k = session.current()
        cands = session.candidates()
        target = made.get(true_die[k])
        n_asked = sum(c["asked"] for c in cands)
        if target is None:
            asked += n_asked
            made[true_die[k]] = session.place(None)[1]
        else:
            asked += [c["die"] for c in cands].index(target) + 1
            session.place(target)
    return asked


@pytest.mark.parametrize("seed", range(4))
def test_session_asks_the_questions_simulate_counts(seed):
    for D, listed, C, _, _, order, dies in (study(seed, N=120), hard_small_study(seed, 1.0)):
        R, T = ranking.small_set_scores(D, listed)
        keys = ["k%03d" % i for i in range(len(D))]
        s = placement.Session(keys, R, T, [keys[i] for i in order])
        true = {keys[i]: d for i, d in zip(order, dies)}
        assert truthful_review(s, true) == ranking.simulate(order, dies, R, T)["decisions"]


def test_session_undo_and_restore_replay_the_same_state():
    D, listed, C, _, _, order, dies = hard_small_study(1, 1.0)
    R, T = ranking.small_set_scores(D, listed)
    keys = ["k%03d" % i for i in range(len(D))]
    s = placement.Session(keys, R, T, [keys[i] for i in order])
    truthful_review(s, {keys[i]: d for i, d in zip(order, dies)})
    full = list(s.log)
    s2 = placement.Session(keys, R, T, [keys[i] for i in order])
    s2.restore(full[:40])
    s4 = placement.Session(keys, R, T, [keys[i] for i in order])
    for k, d in full[:40]:
        s4.place(d if d in s4.placer.members else None)
    assert s2.log == s4.log == full[:40] and s2.candidates() == s4.candidates()
    for _ in range(5):
        s.undo()
    assert s.log == full[:-5]
    s3 = placement.Session(keys, R, T, [keys[i] for i in order])
    s3.restore(full[:-5])
    assert s3.candidates() == s.candidates()
    s3.restore([full[0], full[0]] + full[1:])  # a coin placed twice ends the replay
    assert s3.log == full[:1]
    s3.restore([("not a key", 0)] + full)  # so does a coin outside the set
    assert s3.log == []
    s3.restore([(k, d + 1) for k, d in full])  # and a die not yet made
    assert s3.log == []
    s3.restore([(full[1][0], 0), (full[0][0], 1)])  # another order is a valid log
    assert [k for k, _ in s3.log] == [full[1][0], full[0][0]] and s3.order[:2] == [full[1][0], full[0][0]]
    assert sorted(s3.order) == sorted(s3.base) and s3.current() == full[2][0]


def test_a_set_of_one_coin_scores_without_pairs():
    """A type folder with one coin (or one side photographed once) has no pairs; its scores are 1 x 1."""
    none = pd.DataFrame({"key_a": [], "key_b": [], "p": []})
    R, T, rule = placement.scores(placement.plan(["k1"], []), none)
    assert R.shape == T.shape == (1, 1) and rule == "top3"
    s = placement.Session(["k1"], R, T, ["k1"])
    assert s.candidates() == [] and s.place() == ("k1", 0) and s.current() is None


def test_scores_choose_the_rule_by_set_size(tmp_path):
    rng = np.random.default_rng(0)
    n = 30
    keys = ["s%02d" % i for i in range(n)]
    pairs = [(keys[i], keys[j]) for i in range(n) for j in range(i + 1, n)]
    plan = placement.plan(keys, pairs)
    df = pd.DataFrame(pairs, columns=["key_a", "key_b"]).assign(p=rng.random(len(pairs)))
    R, T, rule = placement.scores(plan, df)
    assert rule == "top3" and R is T and R.shape == (n, n)
    D = np.zeros((n, n))
    ia = [keys.index(a) for a, _ in pairs]
    ib = [keys.index(b) for _, b in pairs]
    D[ia, ib] = D[ib, ia] = df.p.values
    assert np.array_equal(R, ranking.small_set_scores(D, D > 0)[0])
    placement.save(str(tmp_path), "T", "obv", keys, R, T, rule)
    back = placement.load(str(tmp_path))[("T", "obv")]
    assert back[0] == keys and np.array_equal(back[1], R) and back[3] == "top3" and back[4] is None
    assert placement.tie_key(plan, rule) is None  # small sets keep age order among tied dies


def test_session_with_tie_key_asks_what_simulate_counts_and_saves_it(tmp_path):
    """Large-set scores with plateaus and the embedding tie key: the session, a saved-and-loaded session and simulate
    agree, and the key changes the count against age order."""
    for seed in range(4):
        D, listed, C, cos, H, order, dies = study(seed)
        E = ranking.picks(cos, listed, k=5)
        LH = np.where(listed, H, np.nan)
        R, T = ranking.large_set_scores(D, listed, C, cos, E, *ranking.pick_values(D, listed, cos, E, LH, H))
        R = np.round(R * 8) / 8
        tie = cos.astype(np.float32)
        keys = ["k%03d" % i for i in range(len(D))]
        true = {keys[i]: d for i, d in zip(order, dies)}
        want = ranking.simulate(order, dies, R, T, tie=tie)["decisions"]
        assert want != ranking.simulate(order, dies, R, T)["decisions"]
        assert truthful_review(placement.Session(keys, R, T, [keys[i] for i in order], tie=tie), true) == want
        placement.save(str(tmp_path), "T", "s%d" % seed, keys, R, T, "xhstop_maxrank", tie)
        k2, R2, T2, rule2, tie2 = placement.load(str(tmp_path))[("T", "s%d" % seed)]
        assert rule2 == "xhstop_maxrank" and np.array_equal(tie2, tie)
        assert truthful_review(placement.Session(k2, R2, T2, [keys[i] for i in order], tie=tie2), true) == want


def test_large_set_without_embedding_uses_the_shortlist_rule():
    rng = np.random.default_rng(1)
    n = ranking.SMALL_SET + 10
    keys = ["s%03d" % i for i in range(n)]
    C = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    C = (C + C.T) / 2
    pairs = sorted({(keys[i], keys[j]) for i in range(n) for j in rng.choice(n, 8) if i < j})
    plan = placement.plan(keys, pairs, C=C)
    assert plan["picks"] == []
    df = pd.DataFrame(pairs, columns=["key_a", "key_b"]).assign(p=rng.random(len(pairs)))
    R, T, rule = placement.scores(plan, df)
    assert rule == "shortlist"
    D = np.zeros((n, n), np.float32)
    ia = [keys.index(a) for a, _ in pairs]
    ib = [keys.index(b) for _, b in pairs]
    D[ia, ib] = D[ib, ia] = df.p.values
    R2, T2 = ranking.shortlist_scores(D, plan["listed"], C)
    assert np.array_equal(R, R2) and np.array_equal(T, T2)


@pytest.fixture()
def place_live(run_dir):  # noqa: F811
    path, cache, ks, die = run_dir
    pairs = pd.read_csv(os.path.join(path, "pairs.csv"))
    keys = sorted(ks)
    plan = placement.plan(keys, sorted(zip(pairs.key_a, pairs.key_b)))
    R, T, rule = placement.scores(plan, pairs)
    placement.save(path, "T", "obv", keys, R, T, rule)
    study_, httpd, token = serve.server(path, port=0, cache=cache)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield study_, httpd.server_address[1], token, ks, die, path
    httpd.shutdown()
    httpd.server_close()


def test_place_view_places_coins_records_decisions_and_undoes(place_live):
    study_, port, token, ks, die, path = place_live
    status, body = _req(port, "GET", "/api/place?g=0")
    p = json.loads(body)["place"]
    assert status == 200 and p["total"] == len(ks) and p["placed"] == 0 and p["candidates"] == []
    made = {}
    while p["coin"]:
        d = die[p["coin"]]
        cands = [c["die"] for c in p["candidates"]]
        if d in made:
            k = cands.index(made[d])
            body_ = {"g": 0, "die": made[d], "rejected": cands[:k]}
        else:
            body_ = {"g": 0, "die": None, "rejected": [c for c, x in zip(cands, p["candidates"]) if x["asked"]]}
            made[d] = p["dies"]
        status, body = _req(port, "POST", "/api/place", body_, {"X-Token": token})
        assert status == 200
        p = json.loads(body)["place"]
    assert p["placed"] == len(ks) and p["dies"] == len(set(die.values()))
    # the placement binds the dies the Dies view shows
    lab = study_.die_of()
    assert len({lab[k] for k in ks}) == len(set(die.values()))
    for a in ks:
        for b in ks:
            assert (lab[a] == lab[b]) == (die[a] == die[b])
    saved = json.load(open(os.path.join(path, "placement_review.json")))
    assert len(saved["T|obv"]) == len(ks)
    dec = json.load(open(os.path.join(path, "decisions.json")))["decisions"]
    assert {d["decision"] for d in dec} <= {"same", "different"} and any(d["decision"] == "same" for d in dec)
    status, body = _req(port, "POST", "/api/undo", {}, {"X-Token": token})
    assert json.loads(_req(port, "GET", "/api/place?g=0")[1])["place"]["placed"] == len(ks) - 1
    # a restarted server resumes where the review stopped
    again = serve.Study(path, study_.cache)
    assert len(again.sessions[("T", "obv")].log) == len(ks) - 1


def test_place_refuses_unknown_dies_and_foreign_posts(place_live):
    study_, port, token, ks, die, path = place_live
    status, _ = _req(port, "POST", "/api/place", {"g": 0, "die": 7, "rejected": []}, {"X-Token": token})
    assert status == 400
    status, _ = _req(port, "POST", "/api/place", {"g": 0, "die": None, "rejected": []}, {"X-Token": "wrong"})
    assert status == 403
    status, _ = _req(port, "POST", "/api/place", {"g": 5, "die": None, "rejected": []}, {"X-Token": token})
    assert status == 400
    status, _ = _req(port, "POST", "/api/place", {"g": -1, "die": None, "rejected": []}, {"X-Token": token})
    assert status == 400


def test_a_second_click_on_a_stale_page_places_nothing(place_live):
    study_, port, token, ks, die, path = place_live
    first = json.loads(_req(port, "GET", "/api/place?g=0")[1])["place"]["coin"]
    click = {"g": 0, "die": None, "rejected": [], "coin": first}
    status, body = _req(port, "POST", "/api/place", click, {"X-Token": token})
    assert status == 200 and json.loads(body)["place"]["placed"] == 1  # control: the current coin is placed
    status, _ = _req(port, "POST", "/api/place", click, {"X-Token": token})
    assert status == 400
    p = json.loads(_req(port, "GET", "/api/place?g=0")[1])["place"]
    assert p["placed"] == 1 and p["coin"] != first and p["dies"] == 1


def test_reverse_session_with_placed_obverses_asks_what_simulate_counts():
    """A reverse session told each coin's placed obverse die (other) asks exactly the questions simulate counts with
    the die-pair prior, and an obverse placed after the session started still reaches its ranking."""
    for seed in range(3):
        R, T, tie, order, dies = plateau_study(seed)
        pair = obverse_dies(order, dies, seed)
        keys = ["k%03d" % i for i in range(len(R))]
        true = {keys[i]: d for i, d in zip(order, dies)}
        obv = {keys[i]: p for i, p in enumerate(pair) if p is not None}
        want = ranking.simulate(order, dies, R, T, tie=tie, pair=pair)["decisions"]
        assert want != ranking.simulate(order, dies, R, T, tie=tie)["decisions"]
        s = placement.Session(keys, R, T, [keys[i] for i in order], tie=tie, other=lambda: obv)
        assert truthful_review(s, true) == want
        late = {}
        s2 = placement.Session(keys, R, T, [keys[i] for i in order], tie=tie, other=lambda: late)
        late.update(obv)  # the obverses are placed after the reverse session opened
        assert truthful_review(s2, true) == want


def _two_sided_run(tmp_path, n=6):
    """A run folder with one type, six coins with both sides, three dies a side, and its placement scores."""
    coin = ["c%d" % i for i in range(n)]
    ko = ["%016x" % (i + 1) for i in range(n)]
    kr = ["%016x" % (i + 101) for i in range(n)]
    dies = [0, 0, 1, 1, 2, 2]
    rows = []
    for side, ks in (("obv", ko), ("rev", kr)):
        for a in range(n):
            for b in range(a + 1, n):
                rows.append({"key_a": ks[a], "key_b": ks[b], "p": 0.9 if dies[a] == dies[b] else 0.05,
                             "type": "T", "side": side})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    pd.DataFrame({"key": ko + kr, "coin": coin + coin, "side": ["obv"] * n + ["rev"] * n, "type": "T"}).to_csv(
        tmp_path / "dies.csv", index=False)
    json.dump({"study": "two sides"}, open(tmp_path / "run.json", "w"))
    for side, ks in (("obv", ko), ("rev", kr)):
        sub = pairs[pairs.side == side]
        plan = placement.plan(sorted(ks), sorted(zip(sub.key_a, sub.key_b)))
        R, T, rule = placement.scores(plan, sub)
        placement.save(str(tmp_path), "T", side, sorted(ks), R, T, rule)
    return ko, kr, dies


def test_place_keeps_every_coin_through_unreadable_marks_undo_and_reopening(tmp_path):
    """The coin to place, marked unreadable and then restored by undo, comes back as the coin to place. A coin marked
    unreadable after its placement stays in its die, and reopening the review keeps every placement after it."""
    ko, kr, dies = _two_sided_run(tmp_path)
    st = serve.Study(str(tmp_path), str(tmp_path / "cache"))
    s = st.sessions[("T", "obv")]
    first = s.current()
    st.set_unreadable(first, True)
    assert s.current() != first and first not in s.order
    st.undo()
    assert s.current() == first
    st.set_unreadable(first, True)
    st.set_unreadable(first, False)  # marked readable again directly
    assert s.current() == first
    for _ in range(4):
        st.place(0, None, [])
    placed = [k for k, _ in s.log]
    st.set_unreadable(placed[1], True)
    st2 = serve.Study(str(tmp_path), str(tmp_path / "cache"))
    s2 = st2.sessions[("T", "obv")]
    assert s2.log == s.log and s2.current() == s.current() and len(s2.order) == len(s.order)
    st2.undo()  # the history starts empty in a new server: nothing to undo
    assert placed[1] in st2.unreadable


def test_review_server_places_both_sides_in_turn_under_top3_diffused(tmp_path):
    """With both sides of a type under top3_diffused the review server links the two sessions: each side's prior reads
    the other's dies, and the Place view's next group is the side placed next (placement.next_side). Control: under
    top3 the obverse has no prior and the next group is the one asked for."""
    n = 6
    ko, kr, dies = _two_sided_run(tmp_path, n)
    plain = serve.Study(str(tmp_path), str(tmp_path / "cache"))
    assert plain.joint == set() and plain.sessions[("T", "obv")].other is None
    assert [(p["joint"], p["next"]) for p in (plain.place_state(0), plain.place_state(1))] == [(False, 0), (False, 1)]
    assert placement.set_small_rule(str(tmp_path), "top3_diffused") == [("T", "obv"), ("T", "rev")]
    st = serve.Study(str(tmp_path), str(tmp_path / "cache"))
    obv, rev = st.sessions[("T", "obv")], st.sessions[("T", "rev")]
    assert st.joint == {"T"} and obv.other is not None and rev.other is not None
    gi = {g: i for i, g in enumerate(st.place_groups())}
    first = st.place_state(0)["next"]
    assert first in (0, 1) and st.place_state(1)["next"] == first  # the same answer from either side
    assert first == gi[("T", placement.next_side(obv, rev, st.coin))]
    st.place(first, None, [])  # the first coin's surer side starts die 0; its other side is now the one waiting
    other = gi[("T", "rev")] if first == gi[("T", "obv")] else gi[("T", "obv")]
    assert st.place_state(0)["next"] == st.place_state(1)["next"] == other
    placed = obv if first == gi[("T", "obv")] else rev
    waiting = rev if placed is obv else obv
    waiting.candidates()
    k = placed.log[0][0]
    assert waiting.pair[waiting.pos[(kr if placed is obv else ko)[(ko if placed is obv else kr).index(k)]]] == 0
    st.undo()
    waiting.candidates()
    assert waiting.pair == [None] * n


def test_review_server_gives_the_reverse_ranking_the_placed_obverse_dies(tmp_path):
    """In the review server the reverse set of a type learns each coin's obverse die as the reviewer places it in the
    obverse set, and loses it again on undo."""
    n = 6
    ko, kr, dies = _two_sided_run(tmp_path, n)
    st = serve.Study(str(tmp_path), str(tmp_path / "cache"))
    rev = st.sessions[("T", "rev")]
    rev.candidates()
    assert rev.pair == [None] * n
    made = {}
    for _ in range(n):
        k = st.sessions[("T", "obv")].current()
        d = dies[ko.index(k)]
        cands = [c["die"] for c in st.sessions[("T", "obv")].candidates()]
        if d in made:
            st.place(0, made[d], cands[:cands.index(made[d])])
        else:
            made[d] = st.sessions[("T", "obv")].n_dies
            st.place(0, None, [c["die"] for c in st.sessions[("T", "obv")].candidates() if c["asked"]])
    rev.candidates()
    placed = dict(st.sessions[("T", "obv")].log)
    assert rev.pair == [placed[ko[kr.index(k)]] for k in rev.keys]
    st.undo()
    rev.candidates()
    assert sum(p is None for p in rev.pair) == 1
