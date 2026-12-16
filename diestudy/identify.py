"""New coins matched to the dies of a labelled archive, such as Schaefer's archive in the RRDP.

Each new coin is compared with the archive's coins of its type and side (every one up to 250, above that its 80 best
by the coarse screen), every pair is scored as in a die study, and the known dies are ranked by the link probability
of their best-matching coin. When even the best die stays under p 0.5 the coin is reported as a new die. The
archive-wide test of this task left each archive coin out in turn.

Outputs in OUT: identify.csv (one row per new coin and ranked die) and review/index.html, which shows each new coin
aligned to the best coin of each proposed die, so a numismatist confirms or rejects the match.
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import batch, calibrate, candidates, pipeline, review

NEW_DIE_BELOW = 0.5


def _profiles(m):
    return m.profile.fillna("photo") if "profile" in m else pd.Series("photo", index=m.index)


def rank_dies(scored, die_of, coin_of, qinfo, top=5):
    """For each new coin (key_a), the known dies ranked by their best pair: by probability, ties (the calibration's
    floor and steps) broken by the link model's raw score, which the probability follows. Returns the table and,
    per coin, the pairs behind each listed die."""
    rows, best = [], []
    for qk, g in scored.groupby("key_a"):
        g = g.assign(die=g.key_b.map(die_of)).sort_values(["p", "score"], ascending=False, kind="mergesort")
        g = g.drop_duplicates("die").head(top)
        verdict = "known die" if g.p.iloc[0] >= NEW_DIE_BELOW else "new die (best p under %.1f)" % NEW_DIE_BELOW
        for rank, r in enumerate(g.itertuples(index=False), 1):
            rows.append({"coin": qinfo.loc[qk, "coin"], "side": qinfo.loc[qk, "side"], "type": qinfo.loc[qk, "type"],
                         "rank": rank, "die": r.die, "p": round(float(r.p), 4), "score": round(float(r.score), 3),
                         "matched_coin": coin_of[r.key_b], "verdict": verdict if rank == 1 else ""})
        best.append(g.assign(why=["die %s, rank %d" % (d, i) for i, d in enumerate(g.die, 1)]))
    cols = ["coin", "side", "type", "rank", "die", "p", "score", "matched_coin", "verdict"]
    return pd.DataFrame(rows, columns=cols), best


def run(reference, queries, out, cache=None, jobs=1, net=False, xfeat=None, top=5, k=80, link_model=None):
    """reference, queries: manifests (CSV paths or DataFrames) with image, coin, side and type; the reference also
    needs every coin's die. link_model: one model for every pair (default: the shipped photo and print models)."""
    os.makedirs(out, exist_ok=True)
    ref = pipeline.load_manifest(reference) if isinstance(reference, str) else reference.copy()
    qry = pipeline.load_manifest(queries) if isinstance(queries, str) else queries.copy()
    if "die" not in ref or ref.die.isna().any() or (ref.die.astype(str).str.strip() == "").any():
        raise ValueError("Every coin of the archive needs its die in the die column.")
    ref["profile"], qry["profile"] = _profiles(ref), _profiles(qry)
    # absolute: worker processes are reused between runs in one process and keep the folder they started in
    cache = os.path.abspath(cache or os.path.join(out, "cache"))
    paths = ref.image.tolist() + qry.image.tolist()
    keys, errors = batch.prepare_all(paths, cache, n_jobs=jobs, profiles=ref.profile.tolist() + qry.profile.tolist())
    ref, qry = (m[~m.image.astype(str).isin(errors)].copy() for m in (ref, qry))
    for m in (ref, qry):
        m["key"] = [keys[str(p)] for p in m.image]
    from . import deep
    if xfeat is None:
        xfeat = deep.available()
    lm_given = calibrate.LinkModel.load(link_model) if link_model else None
    if lm_given is not None and lm_given.needs_xfeat() and not xfeat:
        raise ValueError("The link model %s uses XFeat, which needs torch. Install it with pip install \"diestudy[xfeat]\"." % link_model)
    if lm_given is not None and lm_given.needs_net() and not net:
        raise ValueError("The link model %s uses the aligned-pair networks. Add --net." % link_model)
    if net:
        from . import verify, weights
        if not deep.available() or not xfeat:
            raise ValueError("The networks need torch and XFeat. Install diestudy with its deep extra, as the README "
                             "shows, and leave out --no-xfeat.")
        if not verify.available():
            weights.ensure()  # the first run with the networks downloads them
        if not verify.available():
            raise ValueError("The networks' files are missing or changed. Type diestudy weights to see which, then "
                             "diestudy weights fetch.")
    if xfeat:
        deep.prepare_all(ref.key.tolist() + qry.key.tolist(), cache, n_jobs=jobs)
    tasks, unmatched = [], []
    for q in qry.itertuples(index=False):
        refs = ref[(ref.type == q.type) & (ref.side == q.side)]
        (tasks.append((q.key, refs.key.tolist())) if len(refs) else unmatched.append(q.coin))
    batch.one_thread_per_worker(jobs)
    cands = Parallel(n_jobs=jobs)(delayed(candidates.coarse_query)(qk, rk, cache, k) for qk, rk in tasks)
    pairs = [(qk, r) for (qk, _), cs in zip(tasks, cands) for r in cs if r != qk]
    scored = batch.score_pairs(pairs, cache, n_jobs=jobs, chunk=max(8, min(60, -(-len(pairs) // (6 * max(1, jobs))))),
                               xfeat=xfeat, progress=True, net=net)
    prof = dict(zip(ref.key, ref.profile)) | dict(zip(qry.key, qry.profile))
    kind = np.where([prof[a] == "photo" and prof[b] == "photo" for a, b in zip(scored.key_a, scored.key_b)],
                    "photo", "print")
    scored["p"], scored["score"] = 0.0, 0.0
    paths = {"photo": link_model, "print": link_model} if link_model else pipeline.default_models(xfeat, net)
    for name, path in paths.items():
        sel = kind == name
        if sel.any():
            lm = calibrate.LinkModel.load(path)
            scored.loc[sel, "p"] = lm.predict(scored[sel])
            scored.loc[sel, "score"] = lm.score(scored[sel])
    res, best_pairs = rank_dies(scored, dict(zip(ref.key, ref.die.astype(str))), dict(zip(ref.key, ref.coin)),
                                qry.set_index("key"), top)
    res.to_csv(os.path.join(out, "identify.csv"), index=False)
    if best_pairs:
        labels = {k: "%s (%s)" % (c, s) for k, c, s in zip(qry.key, qry.coin, qry.side)}
        labels.update({k: "%s, die %s" % (c, d) for k, c, d in zip(ref.key, ref.coin, ref.die.astype(str))})
        review.build(pd.concat(best_pairs, ignore_index=True), cache, os.path.join(out, "review"),
                     "new coins matched to known dies", labels=labels)
    return {"queries": int(len(qry)), "matched": int(res.coin.nunique()) if len(res) else 0,
            "without_reference": unmatched, "pairs_scored": int(len(scored)), "net": bool(net), "xfeat": bool(xfeat)}
