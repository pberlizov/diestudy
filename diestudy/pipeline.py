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
               placement, plots, ranking, review, style)


def load_manifest(path):
    m = pd.read_csv(path)
    need = {"image", "coin", "side"}
    missing = need - set(m.columns)
    if missing:
        raise ValueError("The manifest needs the columns image, coin and side. Missing: %s" % ", ".join(sorted(missing)))
    bad = set(m.side) - {"obv", "rev"}
    if bad:
        raise ValueError("The side column takes obv or rev. Found: %s" % ", ".join(map(str, sorted(bad, key=str))))
    if "type" not in m:
        m["type"] = "all"
    if "label" not in m:
        m["label"] = m.coin.astype(str)
    if m.duplicated(["coin", "side"]).any():
        raise ValueError("Each coin side may appear once in the manifest. Repeated: %s" % ", ".join(map(str, m[m.duplicated(["coin", "side"])].coin.tolist()[:5])))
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
        study="die study", xfeat=None, uri_base=None, net=False, small_rule="top3"):
    """xfeat: None uses XFeat features when torch is installed; threshold and linkage: None takes the setting stored
    with the link model. net: also score pairs with the aligned-pair networks (diestudy.verify); every pair is then
    scored by the archive link model that reads them, and in types and sides above 250 coins the die embedding adds
    each coin's 20 nearest unlisted coins for the measured review (diestudy.placement). small_rule: the rule of the
    Place tab's sets of 250 sides or fewer, top3 or top3_diffused (diestudy.ranking)."""
    os.makedirs(out, exist_ok=True)
    t0, timing = time.time(), {}
    # what was asked, so the review page can run the study again with its decisions (rerun)
    attrs = {} if isinstance(manifest, str) else dict(getattr(manifest, "attrs", {}))
    options = {"manifest": os.path.abspath(manifest) if isinstance(manifest, str) else attrs.get("path"),
               "cwd": attrs.get("cwd") or os.getcwd(),  # relative image paths in the manifest start here
               "link_model": os.path.abspath(link_model) if link_model else None,
               "dup_model": os.path.abspath(dup_model) if dup_model else None,
               "joint_model": os.path.abspath(joint_model) if joint_model else None, "threshold": threshold,
               "linkage": linkage, "coins_per_die": list(coins_per_die), "k_shape": k_shape, "review_n": review_n,
               "draws": draws, "study": study, "xfeat": xfeat, "uri_base": uri_base, "net": bool(net),
               "small_rule": small_rule}
    # absolute: worker processes are reused between runs in one process and keep the folder they started in
    cache = os.path.abspath(cache or os.path.join(out, "cache"))
    m = load_manifest(manifest) if isinstance(manifest, str) else manifest.copy()
    m["profile"] = m.profile.fillna("photo") if "profile" in m else "photo"
    keys, errors = batch.prepare_all(m.image.tolist(), cache, n_jobs=jobs, profiles=m.profile.tolist())
    m["key"] = [keys[str(p)] for p in m.image]
    m = m[~m.image.astype(str).isin(errors)]
    if m.empty and errors:
        raise ValueError("None of the %d images could be prepared. The first error: %s"
                         % (len(errors), next(iter(errors.values()))))
    # rows whose photographs are the same file (a museum export can attach one photograph to two objects) share one
    # key: the image is compared once, never with itself, and those coins come out on the same die
    same_photo = [sorted("%s %s" % (c, s) for c, s in zip(g.coin, g.side)) for _, g in m.groupby("key") if len(g) > 1]
    q = batch.quality_table({str(p): k for p, k in zip(m.image, m.key)}, cache)
    q.to_csv(os.path.join(out, "quality.csv"), index=False)
    from . import deep
    if xfeat is None:
        xfeat = deep.available() and (not link_model or calibrate.LinkModel.load(link_model).needs_xfeat())
    elif xfeat and not deep.available():
        raise ValueError("XFeat needs torch. Install it with pip install \"diestudy[xfeat]\", or add --no-xfeat.")
    if link_model and calibrate.LinkModel.load(link_model).needs_xfeat() and not xfeat:
        raise ValueError("The link model %s uses XFeat, which needs torch. Install it with pip install \"diestudy[xfeat]\"." % link_model)
    if link_model and calibrate.LinkModel.load(link_model).needs_net() and not net:
        raise ValueError("The link model %s uses the aligned-pair networks. Add --net." % link_model)
    if net:
        from . import verify, weights
        if not deep.available():
            raise ValueError("The networks need torch. Install diestudy with its deep extra, as the README shows.")
        if not verify.available():
            weights.ensure()  # the first run with the networks downloads them
        if not verify.available():
            raise ValueError("The networks' files are missing or changed. Type diestudy weights to see which, then "
                             "diestudy weights fetch.")
        if not xfeat:
            raise ValueError("The networks also use XFeat. Remove --no-xfeat.")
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
        raise ValueError("Nothing to compare. Every type and side in the manifest has one coin.")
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
        model_note = ("the link model %s" % os.path.basename(link_model) if link_model else
                      "the photo and print link models%s%s" % (" with XFeat" if xfeat else "",
                                                             " and the archive networks" if net else ""))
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
        model_note = "a link model fitted on this study's %d labelled coins and checked by type" % len(die_of)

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
        R, T, rule = placement.scores(plan, pairs[(pairs.type == typ) & (pairs.side == side)], small_rule=small_rule)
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
                              "label": r.label, "p_min": np.nan, "p_best": np.nan, "truth": die_of.get(r.key, ""), "reviewed": True,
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
            links = [p_of.get(frozenset((r.key, k)), 0.0) for k in same]
            pmin, pbest = (min(links), max(links)) if links else (np.nan, np.nan)
            coin_rows.append({"coin": r.coin, "side": side, "type": typ,
                              "die": "%s %s%d" % (typ, "O" if side == "obv" else "R", lab[r.key]),
                              "key": r.key, "label": r.label, "p_min": pmin, "p_best": pbest,
                              "truth": die_of.get(r.key, ""), "reviewed": any(frozenset((r.key, k)) in {frozenset(x) for x in dec} for k in same),
                              "url": str(getattr(r, "url", "") or "")})
        e = estimate.estimate([lab[k] for k in ks], k=k_shape)
        side_name = "obverse" if side == "obv" else "reverse"
        figures.append(("%s, %s" % (typ, side_name),
                        plots.accumulation([lab[k] for k in ks], e["D_esty2011"], "Dies seen as coins are added"),
                        plots.coins_per_die([lab[k] for k in ks], e["D_esty2011"], "Coins per die")))
        unc = estimate.estimate_with_link_uncertainty(sample_labels(ks, sp, sub.p.values, draws, t_g, lk_g, rng,
                                                                    decisions=gdec), k=k_shape) if len(sp) else {}
        row = {"type": typ, "side": side, **e, **{"Dlink_" + k: v for k, v in unc.items()},
               "doubtful": int(((sub.p_final > 0.05) & (sub.p_final < 0.95)).sum())}
        # the report and the coinage range use the Esty interval of these dies. The Dlink_ columns resolve each doubtful
        # pair by an independent draw; with many doubtful pairs those draws ignore transitivity and merge whole dies (139
        # Maroneia distaters: 59 dies seen, Dlink median 22), so they stay in estimates.csv for reference only
        lo, hi = e["D_lo"], e["D_hi"]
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
        open(os.path.join(out, "chart_%s.svg" % _safe(typ)), "w").write(network.svg(G, str(typ)))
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
    now = datetime.datetime.now(datetime.timezone.utc)
    run_info = {"study": study, "version": __version__, "time": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "cache": os.path.abspath(cache),
                "model": model_note, "clustering": settings_used, "xfeat": bool(xfeat), "net": bool(net),
                "coins_per_die": coins_per_die,
                "k_shape": k_shape, "images": int(len(m)), "pairs_scored": int(len(picks_all)), "prep_errors": errors,
                "same_photograph": same_photo,
                "picks_scored": int(picks_all.pick.sum()), "placement": rules,
                "decisions": len(dec), "charts": charts, "review_queue": int(len(rq)), "duplicates_flagged": int(len(dups)),
                "labelled_coins": len(die_of), "label_check": label_check, "conflicts": len(conf),
                "model_check": {k: lm.report.get("held_out") for k, lm in models.items() if (pairs.pair_profile == k).any()},
                "scorer": scorer, "pairs_reused": int(len(reused)), "pairs_resumed": int(len(resumed)),
                "pairs_new": int(len(todo)), "seconds": timing, "options": options}
    timing["exports"] = round(time.time() - t3, 1)
    timing["total"] = round(time.time() - t0, 1)
    json.dump(run_info, open(os.path.join(out, "run.json"), "w"), indent=1, default=str)
    # pairs.csv and run.json now hold every score: the next run reuses them, so the chunk files can go
    shutil.rmtree(os.path.join(out, "partial_scores"), ignore_errors=True)
    _report(out, study, est, q, run_info, figures, known)
    return run_info


def rerun(out, jobs=1):
    """Run the study in out again with the options of its last run and the decisions in out/decisions.json. The pair
    scores are reused, so only the clustering, estimates and pages are redone."""
    try:
        info = json.load(open(os.path.join(out, "run.json")))
    except (OSError, ValueError):
        info = {}
    o = dict(info.get("options") or {})
    manifest, cwd = o.pop("manifest", None), o.pop("cwd", None)
    if not manifest or not os.path.exists(manifest):
        raise ValueError("This study was made by an older diestudy or from a manifest that has moved. Run it again "
                         "with diestudy study.")
    # the page that asks for the rerun may run in another folder than the first run did
    m = load_manifest(manifest)
    if cwd:
        m["image"] = [p if os.path.isabs(p) else os.path.join(cwd, p) for p in m.image.astype(str)]
    m.attrs.update(path=manifest, cwd=cwd)
    dec = os.path.join(out, "decisions.json")
    o["coins_per_die"] = tuple(o.get("coins_per_die") or (10000, 30000))
    return run(m, out, cache=info.get("cache"), jobs=jobs, decisions=dec if os.path.exists(dec) else None, **o)


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))


def _trust(info, est):
    """Plain statements of how far the numbers can be trusted, for the report."""
    out = ["Link probabilities use %s." % info.get("model", "the link models")]
    checks = {k: v for k, v in (info.get("model_check") or {}).items() if v}
    for kind, held in sorted(checks.items()):
        parts = ["in %.0f %% of %s comparisons" % (100 * v["roc_auc"], "obverse" if s == "obv" else "reverse")
                 for s, v in sorted(held.items())]
        out.append("On issues left out of its fit, the %s link model placed a true die link above an unlinked pair %s."
                   % (kind, " and ".join(parts)))
    lc = info.get("label_check") or {}
    if "roc_auc" in lc:
        out.append("On the coins whose dies you gave, it placed a true link above an unlinked pair in %.0f %% of "
                   "comparisons (%d pairs with %d links)." % (100 * lc["roc_auc"], lc["pairs"], lc["links"]))
    doubt = int(est["doubtful"].sum()) if "doubtful" in est else 0
    decided = int(info.get("decisions", 0))
    if doubt:
        out.append("%d pairs remain in doubt, with a link probability between 0.05 and 0.95, and reviewers have decided "
                   "%d." % (doubt, decided))
        out.append("Treat the die counts as a first draft until the doubtful links are reviewed, because a few missed "
                   "links split dies and Esty's formula enlarges the error. In tests on issues of 50 coins, 100 answers "
                   "brought the die groups to 98 % agreement with the expert's (BCubed F1).")
    else:
        out.append("Every link probability is below 0.05 or above 0.95, and no pair is left in doubt.%s" % (
            " Reviewers have decided %d pairs." % decided if decided else ""))
        out.append("A worn or badly lit coin can still score near zero against its die-mates. The Dies tab of the "
                   "review compares any two coins.")
    return "".join("<p>%s</p>" % html.escape(s) for s in out)


FILES = (("plates.html", "Every die with its coins, ready to print"),
         ("chart_TYPE.svg", "The die-link chart of each type"),
         ("study.xlsx", "Dies, estimates and doubtful pairs in one workbook"),
         ("dies.csv", "Each coin's die and its weakest link"),
         ("estimates.csv", "Die counts and estimates for each type and side"),
         ("pairs.csv", "Every compared pair with its link probability"),
         ("conflicts.csv", "Coins whose links contradict each other"),
         ("quality.csv", "Image measures of each photograph"),
         ("nomisma.ttl", "The die links as Nomisma linked data"),
         ("review/index.html", "The review questions as an offline page"))


def _report(out, study, est, q, info, figures=(), known=None):
    def num(v):
        return "{:,.0f}".format(v) if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v) else ""

    def side_name(s):
        return "Obverse" if s == "obv" else "Reverse"
    rows = []
    for r in est.itertuples(index=False):
        lo, hi = r.D_lo, r.D_hi
        rows.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td><b>%s</b></td><td>%s to %s</td>"
                    "<td>%s to %s</td><td>%s</td></tr>" % (
                        html.escape(str(r.type)), side_name(r.side), num(r.n), num(r.d), num(r.D_esty2011), num(lo),
                        num(hi), num(r.coins_low), num(r.coins_high), num(int(getattr(r, "doubtful", 0)))))
    n_coins = int(known.coin.nunique()) if known is not None and len(known) else int(info.get("images", 0))
    stats = (("Coins", n_coins), ("Dies seen", int(est.d.sum()) if len(est) else 0),
             ("Doubtful links", int(est.doubtful.sum()) if "doubtful" in est else 0),
             ("Decisions", int(info.get("decisions", 0))))
    charts = []
    for t in info.get("charts") or {}:
        path = os.path.join(out, "chart_%s.svg" % _safe(t))
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                charts.append('<div class="chart">%s</div>' % f.read())
    plates = []
    if known is not None and len(known):
        for (typ, sd), g in known.groupby(["type", "side"], sort=True):
            dies = g.groupby("die").key.apply(list).sort_values(key=lambda s: -s.str.len()).head(4)
            cells = "".join('<div class="pdie"><div class="mute">%s, %d coin%s</div><div class="prow">%s</div></div>' % (
                html.escape(str(d).split()[-1]), len(ks), "" if len(ks) == 1 else "s",
                "".join('<img class="coin" src="plates/%s.jpg" alt="">' % html.escape(k) for k in ks[:10]))
                for d, ks in dies.items())
            plates.append("<h3>%s, %s</h3>%s" % (html.escape(str(typ)), side_name(sd).lower(), cells))
    figs = "".join('<h3>%s</h3><div class="figs">%s%s</div>' % (html.escape(t), a, b) for t, a, b in figures)
    flagged = int((q["flags"].fillna("") != "").sum()) if "flags" in q else 0
    files = "".join("<tr><td><code>%s</code></td><td>%s</td></tr>" % (
        '<a href="%s">%s</a>' % (f, f) if f.endswith(".html") else f, d) for f, d in FILES)
    fonts = style.copy_fonts(out)
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%s</title><style>%s%s
main{max-width:1120px;margin:0 auto;padding:48px 28px 80px}
.kicker{font-size:12px;letter-spacing:.09em;text-transform:uppercase;color:var(--mute);margin-bottom:10px}
h1{font-size:34px}
.meta{display:flex;flex-wrap:wrap;gap:6px 22px;color:var(--mute);font-size:13px;margin-top:10px}
.chart{overflow-x:auto;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:8px 0 18px}
.chart svg{display:block}
.pdie{margin:10px 0 16px} .pdie .mute{font-size:12px;margin-bottom:6px}
.prow{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px;max-width:900px}
.figs{display:flex;flex-wrap:wrap;gap:24px} .figs svg{max-width:100%%;height:auto}
td code{font-size:13px}
</style></head><body><main>
<div class="kicker">Die study</div><h1>%s</h1>
<div class="meta"><span>%s photographs</span><span>%s pairs compared</span><span>diestudy %s</span><span>%s</span></div>
<div class="stats">%s</div>
<h2>Dies</h2><table><tr><th>Type</th><th>Side</th><th>Coins</th><th>Dies seen</th><th>Estimated dies</th>
<th>95 %% interval</th><th>Coins struck (%s to %s per die)</th><th>Doubtful links</th></tr>%s</table>
<p class="mute">Estimated dies follow Esty (2011). The interval covers which coins happen to survive. It leaves out the doubtful links, so review them before you publish the count.</p>
<h2>Links</h2>%s
<h2>Plates</h2>%s<p><a href="plates.html">All dies</a></p>
<h2>Reliability</h2>%s%s
<p>To check the doubtful links, run <code>diestudy review %s</code>. Your answers rebuild these results.</p>
<h2>Completeness</h2><p class="mute">A curve that still climbs at the right means many dies are still unseen.</p>%s
<h2>Files</h2><table>%s</table>
</main></body></html>""" % (
        html.escape(study), style.font_faces(fonts), style.css(), html.escape(study), num(info["images"]),
        num(info["pairs_scored"]), info["version"], info["time"][:10],
        "".join('<div class="stat"><b>%s</b><span>%s</span></div>' % (num(v), k) for k, v in stats),
        num(info["coins_per_die"][0]), num(info["coins_per_die"][1]), "".join(rows), "".join(charts) or '<p class="mute">'
        'Die-link charts need both sides of a coin.</p>', "".join(plates), _trust(info, est),
        "<p>Image checks flagged %d photographs (quality.csv).</p>" % flagged if flagged else "", html.escape(out),
        figs, files)
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)
