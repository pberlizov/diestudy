"""One die study from a manifest to a reviewed result.

Manifest (CSV): image, coin, side (obv|rev), and optionally type, die (known label), label, source, license, url.
Outputs in OUT: pairs.csv, dies.csv, estimates.csv, quality.csv, duplicates.csv, review/index.html, chart_<type>.svg,
plates.html, nomisma.ttl, report.html, run.json.
"""
import datetime
import html
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from . import (__version__, batch, calibrate, candidates, cluster, duplicates, estimate, evaluate, export, network,
               placement, plots, ranking, review)


def load_manifest(path):
    m = pd.read_csv(path)
    need = {"image", "coin", "side"}
    missing = need - set(m.columns)
    if missing:
        raise ValueError("manifest lacks columns: %s" % sorted(missing))
    bad = set(m.side) - {"obv", "rev"}
    if bad:
        raise ValueError("side must be obv or rev, found %s" % sorted(bad))
    if "type" not in m:
        m["type"] = "all"
    if "label" not in m:
        m["label"] = m.coin.astype(str)
    if m.duplicated(["coin", "side"]).any():
        raise ValueError("a coin side appears twice in the manifest: %s" % m[m.duplicated(["coin", "side"])].coin.tolist()[:5])
    return m


def sample_labels(keys, pairs, p, draws, threshold, linkage, rng, band=(0.05, 0.95), decisions=None):
    """Clusterings drawn by resolving each undecided doubtful pair at random by its probability p, as a reviewer's
    answer would: a link merges the two dies (as a confirmed link does), no link sets the pair far apart.
    Decided pairs keep their decisions."""
    p = np.asarray(p, float)
    base = dict(decisions or {})
    decided = {frozenset(k) for k in base}
    doubt = [i for i, v in enumerate(p) if band[0] < v < band[1] and frozenset(pairs[i]) not in decided]
    out = []
    for _ in range(draws):
        q, dec = p.copy(), dict(base)
        for i, u in zip(doubt, rng.random(len(doubt))):
            if u < p[i]:
                dec[pairs[i]] = "same"
            else:
                q[i] = 0.0
        lab = cluster.form(keys, pairs, q, dec, threshold, linkage)
        out.append([lab[k] for k in keys])
    return out


SHORTLIST_K = 80  # partners per coin by the coarse screen, above ranking.SMALL_SET coins
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


DERIVED = ("type", "side", "pair_profile", "p", "p_single", "p_final")


def previous_pairs(out, scorer, wanted):
    """Scored pairs of an earlier run in out, made by the same scorer, restricted to the pairs wanted now (their
    model-dependent columns dropped); empty when there is none to reuse."""
    pp, rj = os.path.join(out, "pairs.csv"), os.path.join(out, "run.json")
    if not (os.path.exists(pp) and os.path.exists(rj)):
        return pd.DataFrame()
    try:
        if json.load(open(rj)).get("scorer") != scorer:
            return pd.DataFrame()
        old = pd.read_csv(pp)
    except (ValueError, OSError):
        return pd.DataFrame()
    keep = [(a, b) in wanted for a, b in zip(old.key_a, old.key_b)]
    return old.loc[keep, [c for c in old.columns if c not in DERIVED]].reset_index(drop=True)


def number_dies(labels, keys):
    """Dies numbered as die studies number them: 1 is the die with most coins, ties in the order of the manifest."""
    order = {k: i for i, k in enumerate(keys)}
    members = {}
    for k in keys:
        members.setdefault(labels[k], []).append(k)
    ranked = sorted(members, key=lambda d: (-len(members[d]), min(order[k] for k in members[d])))
    new = {d: i + 1 for i, d in enumerate(ranked)}
    return {k: new[labels[k]] for k in keys}


def default_models(xfeat, net=False):
    """The shipped link models: 'photo' for museum and sale photographs, 'print' for archive plates and photocopies,
    with XFeat features when torch is installed. net: the print model that also reads the aligned-pair network."""
    paths = {prof: os.path.join(MODELS, "link_%s%s.json" % (prof, "_xfeat" if xfeat else ""))
             for prof in ("photo", "print")}
    if net:
        from . import verify
        paths["print"] = os.path.join(verify.net_dir(), (verify.manifest() or {}).get("link_model",
                                                                                    "link_archive_net.json"))
    return paths


def run(manifest, out, cache=None, jobs=1, link_model=None, dup_model=None, decisions=None, threshold=None,
        joint_model=None, linkage=None, coins_per_die=(10000, 30000), k_shape=1.0, review_n=300, draws=30,
        study="die study", xfeat=None, uri_base=None, net=False):
    """xfeat: None uses XFeat features when torch is installed; threshold and linkage: None takes the setting stored
    with the link model. net: also score pairs with the aligned-pair networks (diestudy.verify); every pair is then
    scored by the archive link model that reads them, and in types and sides above 250 coins the die embedding adds
    each coin's 20 nearest unlisted coins for the measured review (diestudy.placement)."""
    os.makedirs(out, exist_ok=True)
    t0, timing = time.time(), {}
    cache = cache or os.path.join(out, "cache")
    m = load_manifest(manifest) if isinstance(manifest, str) else manifest.copy()
    m["profile"] = m.profile.fillna("photo") if "profile" in m else "photo"
    keys, errors = batch.prepare_all(m.image.tolist(), cache, n_jobs=jobs, profiles=m.profile.tolist())
    m["key"] = [keys[str(p)] for p in m.image]
    m = m[~m.image.astype(str).isin(errors)]
    q = batch.quality_table({str(p): k for p, k in zip(m.image, m.key)}, cache)
    q.to_csv(os.path.join(out, "quality.csv"), index=False)
    from . import deep
    if xfeat is None:
        xfeat = deep.available() and (not link_model or calibrate.LinkModel.load(link_model).needs_xfeat())
    elif xfeat and not deep.available():
        raise ValueError("XFeat features need torch: pip install \"diestudy[xfeat]\", or run without XFeat")
    if link_model and calibrate.LinkModel.load(link_model).needs_xfeat() and not xfeat:
        raise ValueError("the link model %s uses XFeat features, which need torch" % link_model)
    if link_model and calibrate.LinkModel.load(link_model).needs_net() and not net:
        raise ValueError("the link model %s reads the aligned-pair network: run with net (--net)" % link_model)
    if net:
        from . import verify
        if not verify.available():
            raise ValueError("the aligned-pair network needs torch and the files listed in %s"
                             % os.path.join(verify.net_dir(), "nets.json"))
        if not xfeat:
            raise ValueError("the network's print model also reads XFeat features: run without --no-xfeat")
    if xfeat:
        deep.prepare_all(m.key.tolist(), cache, n_jobs=jobs)

    all_pairs, group_of, plans, picked = [], {}, {}, set()
    emb_model = None
    for (typ, side), g in m.groupby(["type", "side"]):
        # every pair up to 250 coins; above that, each coin's 80 best partners by a coarse alignment screen (on whole
        # RRDP groups it kept a die-mate for 92-97% of coins; the bag-of-words shortlist kept 24-48% at k=40)
        prs, gkeys, S = candidates.coarse_shortlist(g.key.tolist(), cache, k=SHORTLIST_K, n_jobs=jobs,
                                                    full_below=ranking.SMALL_SET, with_scores=True)
        # above 250 coins, with the networks, the die embedding adds each coin's 20 nearest unlisted coins: scored
        # like the rest, used by the measured review's ranking (diestudy.placement), not by the clustering
        if net and S is not None and emb_model is None:
            from . import embed
            emb_model = embed.load() if embed.available() else False
        plan = placement.plan(gkeys, prs, S, cache, emb_model or None)
        plans[(typ, side)] = plan
        picked.update(plan["picks"])
        all_pairs += prs + plan["picks"]
        group_of.update({p: (typ, side) for p in prs + plan["picks"]})
    if not all_pairs:
        raise ValueError("no pairs to compare: every type and side has a single coin")
    timing["prepare_and_shortlist"] = round(time.time() - t0, 1)
    # pair scores depend only on the two images and the scorer: a rerun (with decisions, or with coins added) reuses
    # those of the previous run in this folder and scores only the new pairs
    scorer = batch.scorer_version(xfeat, net)
    reused = previous_pairs(out, scorer, set(all_pairs))
    done = set(zip(reused.key_a, reused.key_b)) if len(reused) else set()
    # chunks finished by an interrupted run of the same scorer (a crash, a closed laptop) are not scored again
    parts = os.path.join(out, "partial_scores", scorer)
    resumed = batch.read_parts(parts, set(all_pairs) - done)
    done |= set(zip(resumed.key_a, resumed.key_b)) if len(resumed) else set()
    todo = [p for p in all_pairs if p not in done]
    t1 = time.time()
    # one pool over all groups keeps every core busy
    # chunks of up to 60 pairs keep each coin's images in one worker's cache; at least six chunks per worker keep
    # every core busy to the end (with the network a chunk of 60 is about 26 s of work on one core)
    chunk = max(8, min(60, -(-len(todo) // (6 * max(1, jobs)))))
    new = (batch.score_pairs(todo, cache, n_jobs=jobs, chunk=chunk, xfeat=xfeat, progress=True, parts=parts, net=net)
           if todo else None)
    pairs = pd.concat([x for x in (reused, resumed, new) if x is not None and len(x)], ignore_index=True)
    timing["scoring"] = round(time.time() - t1, 1)
    pairs["type"] = [group_of[(a, b)][0] for a, b in zip(pairs.key_a, pairs.key_b)]
    pairs["side"] = [group_of[(a, b)][1] for a, b in zip(pairs.key_a, pairs.key_b)]
    pairs["pick"] = [(a, b) in picked for a, b in zip(pairs.key_a, pairs.key_b)]
    prof = dict(zip(m.key, m.profile))
    # a pair of two photographs is scored by the photo model; a pair with a plate or photocopy by the print model.
    # With the networks every pair is scored by the archive model, as the research scored every new collection
    # (photographs too: Nero, Corpus Nummorum)
    pairs["pair_profile"] = ["photo" if prof[a] == "photo" and prof[b] == "photo" and not net else "print"
                             for a, b in zip(pairs.key_a, pairs.key_b)]

    # die labels may cover all coins, part of them (a die study already begun by hand) or none
    die_of = {}
    if "die" in m:
        die_of = {k: str(d) for k, d in zip(m.key, m.die) if pd.notna(d) and str(d).strip()}
    lab_mask = pairs.key_a.isin(die_of) & pairs.key_b.isin(die_of) & ~pairs.pick
    label_check = {}
    if link_model or lab_mask.sum() < 20:
        paths = {"photo": link_model, "print": link_model} if link_model else default_models(xfeat, net)
        models = {k: calibrate.LinkModel.load(v) for k, v in paths.items()}
        pairs["p"] = 0.0
        for k, lm in models.items():
            sel = pairs.pair_profile == k
            if sel.any():
                pairs.loc[sel, "p"] = lm.predict(pairs[sel])
        model_note = ("link model %s" % link_model if link_model else
                      "shipped models (photo and print%s%s)" % (", with XFeat" if xfeat else "",
                                                                "; every pair with the archive networks" if net else ""))
        if lab_mask.any():
            y = [die_of[a] == die_of[b] for a, b in zip(pairs.key_a[lab_mask], pairs.key_b[lab_mask])]
            label_check = evaluate.pair_metrics(y, pairs.p[lab_mask])
    else:
        cols = calibrate.COLUMNS + calibrate.LOCAL + (calibrate.XFEAT if xfeat else []) + (calibrate.NET if net else [])
        lm = calibrate.LinkModel(cols)
        sub = pairs[lab_mask]
        y = [die_of[a] == die_of[b] for a, b in zip(sub.key_a, sub.key_b)]
        oof = lm.fit(sub, y, groups=sub.type.astype(str) + "/" + sub.side)
        lm.setting = calibrate.LinkModel.load(default_models(xfeat)["photo"]).setting
        pairs["p"] = lm.predict(pairs)
        label_check = evaluate.pair_metrics(y, oof)
        lm.save(os.path.join(out, "link_model.json"))
        models = {"photo": lm, "print": lm}
        model_note = "fitted on this study's own labels (%d labelled coins), checked out-of-fold by type" % len(die_of)

    def setting_for(keys_in_group):
        """Clustering setting for a group: the user's, else the one stored with the model that scores it."""
        kind = "photo" if all(prof[k] == "photo" for k in keys_in_group) and not net else "print"
        s = models[kind].setting or {"linkage": "average", "threshold": 0.5}
        return (threshold if threshold is not None else s["threshold"]), (linkage or s["linkage"])

    # both sides: a fitted two-sided model combines each coin pair's obverse and reverse probabilities
    pairs["p_single"] = pairs.p
    if joint_model:
        from . import joint
        pairs["p"] = joint.apply_model(pairs, dict(zip(m.key, m.coin)), joint.JointModel.load(joint_model))
        model_note += "; both sides combined by %s" % joint_model

    dec = review.read_decisions(decisions) if decisions else {}
    # coins a reviewer marked unreadable are listed but left out of dies and counts, as in a by-eye study
    unread = set(json.load(open(decisions)).get("unreadable", [])) if decisions else set()
    # known die labels bind like reviewer decisions; a decision file overrides them
    for (a, b), same in zip(zip(pairs.key_a[lab_mask], pairs.key_b[lab_mask]),
                            [die_of[a] == die_of[b] for a, b in zip(pairs.key_a[lab_mask], pairs.key_b[lab_mask])]):
        dec.setdefault((a, b), "same" if same else "different")
    pr = list(zip(pairs.key_a, pairs.key_b))
    p_adj = []
    for (a, b), p in zip(pr, pairs.p):
        d = dec.get((a, b)) or dec.get((b, a))
        p_adj.append(1.0 if d == "same" else 0.0 if d == "different" else p)
    pairs["p_final"] = p_adj
    pairs.to_csv(os.path.join(out, "pairs.csv"), index=False)
    # the measured review's rank and stop scores, per type and side (diestudy review --place)
    rules = {}
    for (typ, side), plan in plans.items():
        R, T, rule = placement.scores(plan, pairs[(pairs.type == typ) & (pairs.side == side)])
        placement.save(out, typ, side, plan["keys"], R, T, rule, placement.tie_key(plan, rule))
        rules["%s %s" % (typ, side)] = rule
    picks_all, pairs = pairs, pairs[~pairs.pick]  # the picks serve the ranking only

    t2 = time.time()
    rng = np.random.default_rng(0)
    settings_used = {}
    figures = []
    coin_rows, est_rows, charts = [], [], {}
    for (typ, side), g in m.groupby(["type", "side"]):
        ks = [k for k in g.key if k not in unread]
        sub = pairs[(pairs.type == typ) & (pairs.side == side)]
        sub = sub[~sub.key_a.isin(unread) & ~sub.key_b.isin(unread)]
        sp = list(zip(sub.key_a, sub.key_b))
        for r in g[g.key.isin(unread)].itertuples(index=False):
            coin_rows.append({"coin": r.coin, "side": side, "type": typ, "die": "unreadable", "key": r.key,
                              "label": r.label, "p_min": np.nan, "truth": die_of.get(r.key, ""), "reviewed": True,
                              "url": str(getattr(r, "url", "") or "")})
        if not ks:
            continue
        gdec = {x: v for x, v in dec.items() if x[0] in set(ks) and x[1] in set(ks)}
        t_g, lk_g = setting_for(ks)
        settings_used["%s %s" % (typ, side)] = "%s %.2f" % (lk_g, t_g)
        lab = cluster.form(ks, sp, sub.p.values, gdec, t_g, lk_g)
        lab = number_dies(lab, ks)
        p_of = {frozenset(x): v for x, v in zip(sp, sub.p_final.values)}
        for r in g[~g.key.isin(unread)].itertuples(index=False):
            same = [k for k in ks if lab[k] == lab[r.key] and k != r.key]
            pmin = min((p_of.get(frozenset((r.key, k)), 0.0) for k in same), default=np.nan)
            coin_rows.append({"coin": r.coin, "side": side, "type": typ,
                              "die": "%s %s%d" % (typ, "O" if side == "obv" else "R", lab[r.key]),
                              "key": r.key, "label": r.label, "p_min": pmin,
                              "truth": die_of.get(r.key, ""), "reviewed": any(frozenset((r.key, k)) in {frozenset(x) for x in dec} for k in same),
                              "url": str(getattr(r, "url", "") or "")})
        e = estimate.estimate([lab[k] for k in ks], k=k_shape)
        side_name = "obverse" if side == "obv" else "reverse"
        figures.append(("%s, %s" % (typ, side_name),
                        plots.accumulation([lab[k] for k in ks], e["D_esty2011"], "dies seen, %s %s" % (typ, side_name)),
                        plots.coins_per_die([lab[k] for k in ks], e["D_esty2011"], "coins per die, %s %s" % (typ, side_name))))
        unc = estimate.estimate_with_link_uncertainty(sample_labels(ks, sp, sub.p.values, draws, t_g, lk_g, rng,
                                                                    decisions=gdec), k=k_shape) if len(sp) else {}
        row = {"type": typ, "side": side, **e, **{"Dlink_" + k: v for k, v in unc.items()},
               "doubtful": int(((sub.p_final > 0.05) & (sub.p_final < 0.95)).sum())}
        lo = unc.get("D_lo", e["D_lo"])
        hi = unc.get("D_hi", e["D_hi"])
        row.update(estimate.coinage_size(e["D_esty2011"], lo, hi, coins_per_die))
        if ks and all(k in die_of for k in ks):
            row.update({"truth_" + k: v for k, v in evaluate.cluster_metrics({k: die_of[k] for k in ks}, lab).items()})
            row.update({"truth_D_esty2011": estimate.esty2011(*[estimate.counts([die_of[k] for k in ks])[x] for x in ("n", "d")])})
        est_rows.append(row)
    timing["dies_and_estimates"] = round(time.time() - t2, 1)
    t3 = time.time()
    coins = pd.DataFrame(coin_rows)
    export.die_table(coins).to_csv(os.path.join(out, "dies.csv"), index=False)
    est = pd.DataFrame(est_rows)
    est.to_csv(os.path.join(out, "estimates.csv"), index=False)
    # transitivity conflicts (a~b and b~c strongly, a vs c strongly apart): signs of a duplicate, a bad photo or a
    # mislabel; listed for review
    known = coins[coins.die != "unreadable"]
    kp = pairs[pairs.key_a.isin(known.key) & pairs.key_b.isin(known.key)]
    conf = cluster.conflicts(dict(zip(known.key, known.die)), list(zip(kp.key_a, kp.key_b)), list(kp.p_final))
    pd.DataFrame(conf, columns=["key_a", "hub", "key_c", "p_ac"]).to_csv(os.path.join(out, "conflicts.csv"), index=False)

    for typ, g in known.groupby("type"):
        o = g[g.side == "obv"].set_index("coin").die
        rv = g[g.side == "rev"].set_index("coin").die
        G = network.link_graph([(c, o.get(c), rv.get(c)) for c in sorted(set(o.index) | set(rv.index))])
        open(os.path.join(out, "chart_%s.svg" % _safe(typ)), "w").write(network.svg(G, "Die links: %s" % typ))
        charts[typ] = network.summary(G)

    dups = pd.DataFrame()
    if dup_model:
        dups = duplicates.flag(pairs, pairs.p_final, duplicates.DuplicateModel.load(dup_model))
        dups.to_csv(os.path.join(out, "duplicates.csv"), index=False)

    labels = dict(zip(m.key, m.label.astype(str)))
    rq = review.impact_queue(kp.assign(p=kp.p_final), dict(zip(known.key, known.die)), n=review_n)
    urls = dict(zip(m.key, m.url.astype(str))) if "url" in m else {}
    # only reviewer decisions are pre-filled in the page; die labels from the manifest bind silently
    prior = {"%s|%s" % k: v for k, v in (review.read_decisions(decisions).items() if decisions else [])}
    review.build(rq, cache, os.path.join(out, "review"), study, labels=labels, prior=prior, urls=urls)
    export.plates(known, {(r.coin, r.side): r.key for r in known.itertuples()}, cache, out, "Die plates: %s" % study)
    export.workbook(os.path.join(out, "study.xlsx"), coins, est, q, pairs)
    open(os.path.join(out, "nomisma.ttl"), "w").write(
        export.nomisma_turtle(known, die_base=(uri_base or "https://example.org/%s" % _safe(study)).rstrip("/") + "/die",
                              dataset_uri=(uri_base or "https://example.org/%s" % _safe(study)).rstrip("/")))
    run_info = {"study": study, "version": __version__, "time": datetime.datetime.utcnow().isoformat() + "Z",
                "model": model_note, "clustering": settings_used, "xfeat": bool(xfeat), "net": bool(net),
                "coins_per_die": coins_per_die,
                "k_shape": k_shape, "images": int(len(m)), "pairs_scored": int(len(picks_all)), "prep_errors": errors,
                "picks_scored": int(picks_all.pick.sum()), "placement": rules,
                "decisions": len(dec), "charts": charts, "review_queue": int(len(rq)), "duplicates_flagged": int(len(dups)),
                "labelled_coins": len(die_of), "label_check": label_check, "conflicts": len(conf),
                "model_check": {k: lm.report.get("held_out") for k, lm in models.items() if (pairs.pair_profile == k).any()},
                "scorer": scorer, "pairs_reused": int(len(reused)), "pairs_resumed": int(len(resumed)),
                "pairs_new": int(len(todo)), "seconds": timing}
    timing["exports"] = round(time.time() - t3, 1)
    timing["total"] = round(time.time() - t0, 1)
    json.dump(run_info, open(os.path.join(out, "run.json"), "w"), indent=1, default=str)
    # pairs.csv and run.json now hold every score: the next run reuses them, so the chunk files can go
    shutil.rmtree(os.path.join(out, "partial_scores"), ignore_errors=True)
    _report(out, study, est, q, run_info, figures)
    return run_info


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))


def _trust(info, est):
    """Plain statements of how far the numbers can be trusted, for the report."""
    out = []
    checks = {k: v for k, v in (info.get("model_check") or {}).items() if v}
    for kind, held in sorted(checks.items()):
        parts = ["%s ROC AUC %.2f" % ("obverse" if s == "obv" else "reverse", v["roc_auc"]) for s, v in sorted(held.items())]
        out.append("The %s link model, tested on issues it was not fitted on, ranks true die links above false pairs "
                   "with %s." % (kind, " and ".join(parts)))
    lc = info.get("label_check") or {}
    if "roc_auc" in lc:
        out.append("On the coins whose dies you gave, it reaches ROC AUC %.2f over %d pairs (%d links)." % (
            lc["roc_auc"], lc["pairs"], lc["links"]))
    doubt = int(est["doubtful"].sum()) if "doubtful" in est else 0
    decided = int(info.get("decisions", 0))
    if doubt:
        out.append("%d pairs remain doubtful (link probability between 0.05 and 0.95) and %d have been decided by a "
                   "reviewer." % (doubt, decided))
        out.append("Until the doubtful links are reviewed, treat the die counts as a first draft: a few missed links "
                   "split dies, and Esty's formula magnifies that. In tests on 50-coin issues, about 100 answers "
                   "brought die grouping to 0.98 (BCubed F1).")
    else:
        out.append("No pair is doubtful (every link probability is below 0.05 or above 0.95)%s. A link the model "
                   "scores near zero can still be a true one on a worn or badly lit coin: the Dies tab of the review "
                   "compares any two coins you want to check." % (
                       "; %d pairs were decided by a reviewer" % decided if decided else ""))
    return "".join("<p>%s</p>" % html.escape(s) for s in out)


def _report(out, study, est, q, info, figures=()):
    def fmt(v):
        return "%.0f" % v if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else "-"
    rows = []
    for r in est.itertuples(index=False):
        rows.append("<tr><td>%s</td><td>%s</td><td>%d</td><td>%d</td><td>%d</td><td>%.2f</td><td>%s</td><td>%s-%s</td>"
                    "<td>%s-%s</td><td>%s</td><td>%d</td></tr>" % (
                        html.escape(str(r.type)), "obverse" if r.side == "obv" else "reverse", r.n, r.d, r.d1,
                        r.coverage, fmt(r.D_esty2011), fmt(getattr(r, "Dlink_D_lo", r.D_lo)),
                        fmt(getattr(r, "Dlink_D_hi", r.D_hi)), fmt(r.coins_low), fmt(r.coins_high),
                        fmt(getattr(r, "new_dies_if_doubled", float("nan"))),
                        int(getattr(r, "doubtful", 0))))
    flags = q["flags"].fillna("").replace("", "none").value_counts().to_dict()
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Die study report</title><style>body{font:15px/1.45 system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;background:#fafaf7;color:#1d1d1b}
@media (prefers-color-scheme: dark){body{background:#161616;color:#eee}} table{border-collapse:collapse;width:100%%;font-size:14px}
th,td{border-bottom:1px solid #ccc;padding:5px 8px;text-align:right} th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
.mut{color:#888} a{color:#3a6ea5} code{background:rgba(127,127,127,.15);padding:1px 4px;border-radius:3px}</style></head><body>
<h1>%s</h1><p class="mut">diestudy %s &middot; %s &middot; %d images &middot; %d pairs scored &middot; %s</p>
<h2>Dies and coinage size</h2><table><tr><th>Type</th><th>Side</th><th>Coins</th><th>Dies seen</th><th>Seen once</th><th>Coverage</th>
<th>Dies, Esty 2011</th><th>95%% interval</th><th>Coins struck (%s-%s per die)</th><th>New dies if the sample doubled</th><th>Doubtful links</th></tr>%s</table>
<p class="mut">The interval includes doubt about individual links: doubtful pairs were resolved at random %d times by their link probability and the study recounted.</p>
<h2>How far to trust these numbers</h2>%s
<h2>Check and finish</h2><ul><li>Review: <code>diestudy review %s</code> opens the live review (the dies re-form after every answer; the Dies tab compares any two coins). The offline page <a href="review/index.html">review/index.html</a> holds %d questions. Rerun with <code>--decisions decisions.json</code> to rebuild these results.</li>
<li><a href="plates.html">Die plates</a></li>%s<li>conflicts.csv: three-way contradictions worth a look</li><li>Data: study.xlsx (dies, estimates, image quality, doubtful pairs), dies.csv, pairs.csv, estimates.csv, quality.csv, nomisma.ttl</li></ul>
<h2>Image quality</h2><p>%s</p>
<h2>How complete is the sample</h2><p class="mut">Left: dies seen as coins are added in random order; a curve still climbing
means many dies are unseen. Right: dies seen once, twice and so on, against Esty's geometric model.</p>__FIGURES__</body></html>""" % (
        html.escape(study), info["version"], info["time"][:16], info["images"], info["pairs_scored"], html.escape(info["model"]),
        info["coins_per_die"][0], info["coins_per_die"][1], "".join(rows), 30, _trust(info, est), html.escape(out),
        info["review_queue"],
        "".join('<li><a href="chart_%s.svg">Die-link chart: %s</a></li>' % (_safe(t), html.escape(str(t))) for t in info["charts"]),
        html.escape(", ".join("%s: %d" % (k, v) for k, v in flags.items())))
    figs = "".join('<h3>%s</h3><div style="display:flex;flex-wrap:wrap;gap:12px">%s%s</div>' % (html.escape(t), a, b)
                   for t, a, b in figures)
    page = page.replace("__FIGURES__", figs)
    open(os.path.join(out, "report.html"), "w", encoding="utf-8").write(page)
