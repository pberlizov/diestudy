"""Command line.

  diestudy study PHOTOS/ OUT/                      a folder of photographs to a reviewed die study, in one command
  diestudy init PHOTOS/ [--out OUT/]               only the manifest: names, folders and two-coin photos read
  diestudy run MANIFEST.csv OUT/ [--decisions decisions.json] [--jobs 8]
  diestudy identify ARCHIVE.csv NEW.csv OUT/ [--net]   new coins matched to the known dies of a labelled archive
  diestudy review OUT/ [--port 8765]               live review of a run in the browser, on this computer only
  diestudy synth OUT/ [--types 3] [--seed 0]      writes a synthetic study with known dies, for a first try
  diestudy estimate DIES.csv                       die counts and Esty estimates per type and side
  diestudy weights [fetch]                         the trained weights: which are here; fetch them (131 MB)
"""
import argparse
import json
import os

import cv2
import pandas as pd

from . import estimate, pipeline, prep, synth


def _run_args(r):
    r.add_argument("--model", help="one link model for every pair (default: the shipped photo and print models)")
    r.add_argument("--duplicates-model")
    r.add_argument("--joint-model", help="two-sided model: combine each coin pair's obverse and reverse probabilities")
    r.add_argument("--decisions")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--threshold", type=float, help="link probability at which coins join a die (default: the model's)")
    r.add_argument("--linkage", choices=["single", "average", "complete"])
    r.add_argument("--no-xfeat", action="store_true", help="skip XFeat features even when torch is installed")
    r.add_argument("--net", action="store_true",
                   help="add the aligned-pair network to plates and photocopies (needs torch and its weights)")
    r.add_argument("--coins-per-die", default="10000,30000")
    r.add_argument("--study", default="die study")
    r.add_argument("--uri-base", help="web address under which your dies are published, for nomisma.ttl (default example.org)")
    r.add_argument("--cache")


def _run(a, manifest, out):
    lo, hi = (int(x) for x in a.coins_per_die.split(","))
    return pipeline.run(manifest, out, cache=a.cache, jobs=a.jobs, link_model=a.model, dup_model=a.duplicates_model,
                        decisions=a.decisions, threshold=a.threshold, linkage=a.linkage, coins_per_die=(lo, hi),
                        joint_model=a.joint_model, study=a.study, xfeat=False if a.no_xfeat else None,
                        uri_base=a.uri_base, net=a.net)


def _init(folder, out, reverse_first, prints):
    from . import intake
    os.makedirs(out, exist_ok=True)
    m, problems = intake.scan(folder, out, reverse_first=reverse_first, profile="print" if prints else "photo")
    path = os.path.join(out, "manifest.csv")
    m.drop(columns=[c for c in ("source_image",) if c in m and m[c].isna().all()]).to_csv(path, index=False)
    print("%d coins, %d images (%d obverse, %d reverse) in %d type(s); manifest: %s" % (
        m.coin.nunique(), len(m), int((m.side == "obv").sum()), int((m.side == "rev").sum()), m.type.nunique(), path))
    for p, why in problems:
        print("  left out %s: %s" % (p, why))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="diestudy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("study", help="a folder of photographs (or a manifest) to a die study, then live review")
    st.add_argument("photos", help="folder of photographs, or a manifest CSV")
    st.add_argument("out")
    st.add_argument("--prints", action="store_true", help="the images are catalogue plates or photocopies")
    st.add_argument("--reverse-first", action="store_true", help="two-coin photographs show the reverse on the left")
    st.add_argument("--no-review", action="store_true", help="stop after the report; review later with diestudy review")
    st.add_argument("--port", type=int, default=8765)
    _run_args(st)
    it = sub.add_parser("init", help="manifest for a folder of photographs (file names, subfolders, two-coin photos)")
    it.add_argument("photos")
    it.add_argument("--out", help="folder for manifest.csv and split images (default: PHOTOS_study)")
    it.add_argument("--prints", action="store_true")
    it.add_argument("--reverse-first", action="store_true")
    r = sub.add_parser("run", help="run a die study from a manifest")
    r.add_argument("manifest")
    r.add_argument("out")
    _run_args(r)
    idf = sub.add_parser("identify", help="match new coins to the known dies of a labelled archive")
    idf.add_argument("reference", help="manifest of the archive: image, coin, side, type and die of every coin")
    idf.add_argument("queries", help="manifest of the new coins: image, coin, side and type")
    idf.add_argument("out")
    idf.add_argument("--top", type=int, default=5, help="dies listed per new coin")
    idf.add_argument("--net", action="store_true", help="add the aligned-pair network (needs torch and its weights)")
    idf.add_argument("--model", help="one link model for every pair (default: the shipped photo and print models)")
    idf.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    idf.add_argument("--cache")
    s = sub.add_parser("synth", help="write a synthetic study with known dies")
    s.add_argument("out")
    s.add_argument("--types", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--label-share", type=float, default=1.0,
                   help="share of coins whose die is given in the manifest; the rest keep it in true_die only")
    e = sub.add_parser("estimate", help="estimate original dies from a dies.csv")
    e.add_argument("dies")
    n = sub.add_parser("ingest-nomisma", help="manifest of die-labelled coins from Nomisma (e.g. RRDP)")
    n.add_argument("out_csv")
    n.add_argument("--die-prefix", help="only dies whose URI starts with this, e.g. https://numismatics.org/rrdp/id/rrc-44")
    i = sub.add_parser("ingest-iiif", help="manifest rows from IIIF manifests (one URL per line in a file)")
    i.add_argument("urls_file")
    i.add_argument("out_csv")
    rv = sub.add_parser("review", help="live review of a run at http://127.0.0.1:PORT/ (this computer only)")
    rv.add_argument("out")
    rv.add_argument("--port", type=int, default=8765)
    rv.add_argument("--cache")
    md = sub.add_parser("merge-decisions", help="combine several reviewers' decisions.json files; disputes listed")
    md.add_argument("out_json")
    md.add_argument("inputs", nargs="+")
    w = sub.add_parser("weights", help="the trained weights: which are here and verified; `fetch` downloads them")
    w.add_argument("action", nargs="?", choices=["status", "fetch"], default="status")
    w.add_argument("--url", help="where to fetch from (default: DIESTUDY_WEIGHTS_URL, else this release's files)")
    f = sub.add_parser("fetch", help="download the image_url column of a manifest politely and fill in image paths")
    f.add_argument("manifest")
    f.add_argument("out_dir")
    f.add_argument("--rate", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.cmd == "study":
        manifest = a.photos if a.photos.lower().endswith(".csv") else _init(a.photos, a.out, a.reverse_first, a.prints)
        info = _run(a, manifest, a.out)
        print("report: %s (%d images, %d pairs scored, %s)" % (os.path.join(a.out, "report.html"), info["images"],
                                                               info["pairs_scored"], info["model"]))
        if not a.no_review:
            from . import serve
            serve.serve(a.out, port=a.port, cache=a.cache, open_browser=True)
        return
    if a.cmd == "weights":
        from . import weights
        if a.action == "fetch":
            weights.fetch(base_url=a.url)
        for e, path, ok in weights.status():
            print("%-6s %-22s %s" % ("ok" if ok else ("WRONG" if path else "absent"), e["file"],
                                     path or "(run: diestudy weights fetch)"))
        print("weights folder: %s" % weights.home())
        return
    if a.cmd == "init":
        _init(a.photos, a.out or a.photos.rstrip("/\\") + "_study", a.reverse_first, a.prints)
        return
    if a.cmd == "review":
        from . import serve
        serve.serve(a.out, port=a.port, cache=a.cache)
        return
    if a.cmd == "merge-decisions":
        from . import review
        merged, disputed = review.merge_decisions(a.inputs)
        review.write_decisions(a.out_json, merged)
        print("%d decisions merged, %d disputed (left undecided):" % (len(merged), len(disputed)))
        for d in disputed[:50]:
            print("  %s | %s  same: %s  different: %s" % (d["a"], d["b"], ",".join(d["same"]), ",".join(d["different"])))
        return
    if a.cmd in ("ingest-nomisma", "ingest-iiif", "fetch"):
        from . import ingest
        if a.cmd == "ingest-nomisma":
            rows = list(ingest.nomisma_dies(a.die_prefix))
            pd.DataFrame(rows).to_csv(a.out_csv, index=False)
            print("wrote %d coin sides" % len(rows))
        elif a.cmd == "ingest-iiif":
            rows = []
            for k, url in enumerate(l.strip() for l in open(a.urls_file) if l.strip()):
                for r in ingest.iiif_images(url):
                    rows.append(dict(r, coin="m%04d" % k, manifest=url))
            pd.DataFrame(rows).to_csv(a.out_csv, index=False)
            print("wrote %d canvases; check the side column before running" % len(rows))
        else:
            m = pd.read_csv(a.manifest)
            got = ingest.fetch(m.image_url.tolist(), a.out_dir, rate=a.rate)
            m["image"] = m.image_url.map(got)
            m.to_csv(a.manifest, index=False)
            print("downloaded %d of %d" % (m.image.notna().sum(), len(m)))
        return
    if a.cmd == "run":
        info = _run(a, a.manifest, a.out)
        print(json.dumps({k: v for k, v in info.items() if k != "prep_errors"}, indent=1, default=str))
        print("report:", os.path.join(a.out, "report.html"))
    elif a.cmd == "identify":
        from . import identify
        info = identify.run(a.reference, a.queries, a.out, cache=a.cache, jobs=a.jobs, net=a.net, top=a.top,
                            link_model=a.model)
        print(json.dumps(info, indent=1, default=str))
        print("matches:", os.path.join(a.out, "identify.csv"), "| review:", os.path.join(a.out, "review", "index.html"))
    elif a.cmd == "synth":
        import numpy as np
        os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
        rng = np.random.default_rng(a.seed + 1000)
        rows = []
        for i, it in enumerate(synth.make_study(n_types=a.types, seed=a.seed)):
            p = os.path.join(a.out, "images", "c%04d.jpg" % i)
            prep.save_image(p, it["image"])
            rows.append({"image": os.path.abspath(p), "coin": "c%04d" % i, "side": "obv", "type": it["type"],
                         "die": it["die"] if rng.random() < a.label_share else "", "true_die": it["die"],
                         "specimen": it["specimen"], "duplicate_of": it["duplicate_of"] or ""})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "manifest.csv"), index=False)
        print("wrote %d images and manifest.csv" % len(rows))
    elif a.cmd == "estimate":
        d = pd.read_csv(a.dies)
        for (t, side), g in d.groupby(["type", "side"]):
            print(t, side, json.dumps(estimate.estimate(g.die.tolist()), default=str))


if __name__ == "__main__":
    main()
