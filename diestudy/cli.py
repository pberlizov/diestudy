"""Command line.

  diestudy                               open the start page in the browser: choose a folder, run, review
  diestudy study PHOTOS/                 find the dies in a folder of photographs and open the review
  diestudy review PHOTOS_study/          open the review of a finished study again
  diestudy identify ARCHIVE.csv NEW.csv OUT/   match new coins to the dies of a labelled archive
  diestudy weights fetch                 download the trained networks (131 MB)

`diestudy COMMAND --help` lists the options of each command.
"""
import argparse
import os
import sys

import pandas as pd

from . import __version__, default_jobs

EXAMPLES = """examples:
  diestudy                               open the start page in the browser
  diestudy study photos/                 find the dies in a folder of photographs and open the review
  diestudy study photos/ --prints        the same for catalogue plates or photocopies
  diestudy study photos/ --model greek   the same with the model fitted on Greek coins
  diestudy review photos_study/          open the review of a finished study again
  diestudy weights fetch                 download the trained networks (131 MB)
"""


def _probability(s):
    try:
        v = float(s)
    except ValueError:
        v = -1.0
    if not 0.0 < v < 1.0:
        raise argparse.ArgumentTypeError("takes a probability between 0 and 1, as in 0.5")
    return v


def _output_range(s):
    """LOW,HIGH coins struck by one die, or one number for both."""
    parts = [x.strip() for x in str(s).split(",")]
    try:
        lo, hi = int(parts[0]), int(parts[-1])
    except ValueError:
        lo = hi = 0
    if len(parts) > 2 or not 0 < lo <= hi:
        raise argparse.ArgumentTypeError("takes two whole numbers without thousands separators, as in 10000,30000")
    return lo, hi


def _run_args(r):
    r.add_argument("--prints", action="store_true", help="the images are catalogue plates or photocopies (in a "
                   "manifest, for the rows whose profile column is empty or missing)")
    r.add_argument("--study", help="name of the study, shown in the report (default the folder's name)")
    r.add_argument("--net", action="store_true",
                   help="add the aligned-pair networks (best on plates and photocopies; needs torch and the weights)")
    r.add_argument("--decisions", help="decisions.json of an earlier review, to rerun the study with them")
    r.add_argument("--jobs", type=int, default=default_jobs(),
                   help="processor cores to use (default all but one)")
    r.add_argument("--cache", help="folder for prepared images, to reuse them across runs")
    r.add_argument("--model", help="link model for every pair: greek for Greek coins, archive for the Roman archive, or "
                   "a JSON file (default the photo and print models, by the kind of each image)")
    r.add_argument("--duplicates-model", help="model for photographs of the same coin")
    r.add_argument("--joint-model", help="model that combines the obverse and reverse of each coin pair")
    r.add_argument("--threshold", type=_probability,
                   help="link probability at which coins join a die (default the model's)")
    r.add_argument("--linkage", choices=["single", "average", "complete"], help="clustering rule (default the model's)")
    r.add_argument("--no-xfeat", action="store_true", help="leave out XFeat features even when torch is installed")
    r.add_argument("--coins-per-die", default="10000,30000", type=_output_range,
                   help="low and high output of one die, for the coinage estimate (default 10000,30000)")
    r.add_argument("--uri-base", help="web address of your published dies, for nomisma.ttl (default example.org)")
    r.add_argument("--ranking", choices=["top3", "top3_diffused"], default="top3",
                   help="order of the dies in the Place tab for sets of 250 sides or fewer: top3 (default), or "
                   "top3_diffused, which also follows chains of links and places each coin's two sides together, the "
                   "surer side first")


SHIPPED = {"greek": "link_greek_net.json", "archive": "link_archive_net.json"}


def _model(name, net):
    """A link model shipped with the package, by name, or a JSON file. Both shipped models read the networks."""
    if name in SHIPPED:
        from . import verify
        return os.path.join(verify.NET_DIR, SHIPPED[name]), True
    return name, net


def _prints_manifest(manifest, out):
    """--prints with a manifest CSV: rows without a profile are plates or photocopies. The filled manifest, with the
    full path of each image, is written to OUT/manifest.csv and run; the file given is left as it is. (0.4.0 ignored
    --prints for a CSV without a word, and plates were prepared as photographs.)"""
    from . import pipeline
    m = pipeline.load_manifest(manifest)
    blank = m.profile.isna() | (m.profile.astype(str).str.strip() == "") if "profile" in m else pd.Series(True, m.index)
    if not blank.any():  # a manifest built from a folder with --prints, or one that sets every profile itself
        return manifest
    m["profile"] = m.profile.where(~blank, "print") if "profile" in m else "print"
    m["image"] = [os.path.abspath(p) for p in m.image.astype(str)]
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "manifest.csv")
    m.to_csv(path, index=False)
    print("--prints: %d of %d images taken as plates or photocopies. Manifest: %s" % (int(blank.sum()), len(m), path))
    return path


def _run(a, manifest, out):
    from . import pipeline
    if a.prints:
        manifest = _prints_manifest(manifest, out)
    lo, hi = a.coins_per_die
    model, net = _model(a.model, a.net)
    return pipeline.run(manifest, out, cache=a.cache, jobs=a.jobs, link_model=model, dup_model=a.duplicates_model,
                        decisions=a.decisions, threshold=a.threshold, linkage=a.linkage, coins_per_die=(lo, hi),
                        joint_model=a.joint_model, study=a.study or "die study", xfeat=False if a.no_xfeat else None,
                        uri_base=a.uri_base, net=net, small_rule=a.ranking)


def _init(folder, out, reverse_first, prints):
    from . import intake
    if not os.path.isdir(folder):
        raise ValueError("Cannot find the folder %s." % folder)
    made = not os.path.isdir(out)
    os.makedirs(out, exist_ok=True)
    m, problems = intake.scan(folder, out, reverse_first=reverse_first, profile="print" if prints else "photo")
    if not len(m) and not problems:
        if made and not os.listdir(out):
            os.rmdir(out)
        raise ValueError("No photographs in %s. diestudy reads .jpg, .jpeg, .png, .tif, .tiff, .webp and .bmp files."
                         % folder)
    path = os.path.join(out, "manifest.csv")
    m.drop(columns=[c for c in ("source_image",) if c in m and m[c].isna().all()]).to_csv(path, index=False)
    print("%d coin%s and %d images (%d obverse, %d reverse) in %d type%s." % (
        m.coin.nunique(), "" if m.coin.nunique() == 1 else "s", len(m), int((m.side == "obv").sum()),
        int((m.side == "rev").sum()), m.type.nunique(),
        "" if m.type.nunique() == 1 else "s"))
    print("Manifest: %s" % path)
    for p, why in problems:
        print("  Left out %s: %s" % (p, why))
    return path


def _default_out(photos):
    base = os.path.splitext(photos)[0] if photos.lower().endswith(".csv") else photos.rstrip("/\\")
    return base + "_study"


def _study(a):
    """The study command up to the review: scan the folder, run, summarise. A study folder that already holds a
    reviewer's decisions.json runs with them, so typing the same command after a review updates the results.
    Returns the study folder."""
    from . import start
    out = a.out or _default_out(a.photos)
    if not a.study and not a.photos.lower().endswith(".csv"):
        a.study = os.path.basename(os.path.abspath(a.photos.rstrip("/\\")))
    earlier = os.path.join(out, "decisions.json")
    if not a.decisions and os.path.exists(earlier):
        a.decisions = earlier
        n = start.answers(earlier)
        print("Using your %d earlier answer%s in %s." % (n, "" if n == 1 else "s", earlier))
    manifest = a.photos if a.photos.lower().endswith(".csv") else _init(a.photos, out, a.reverse_first, a.prints)
    _summary(out, _run(a, manifest, out))
    start.remember(out, a.photos)
    return out


def _summary(out, info):
    print("%s images, %s pairs compared." % (format(info["images"], ","), format(info["pairs_scored"], ",")))
    bad = sorted(info.get("prep_errors") or {})
    if bad:
        print("Left out %d image%s that could not be read:" % (len(bad), "" if len(bad) == 1 else "s"))
        for p in bad[:20]:
            print("  %s" % p)
        if len(bad) > 20:
            print("  and %d more, listed in run.json" % (len(bad) - 20))
    same = info.get("same_photograph") or []
    if same:
        print("%d photograph%s used for more than one coin (identical files), compared once, so those coins share a "
              "die:" % (len(same), " is" if len(same) == 1 else "s are"))
        for g in same[:20]:
            print("  %s" % ", ".join(g))
        if len(same) > 20:
            print("  and %d more, listed in run.json" % (len(same) - 20))
    print("Report: %s" % os.path.join(out, "report.html"))


def _parser():
    ap = argparse.ArgumentParser(prog="diestudy", description="Die studies of hand-struck coins.",
                                 epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version="diestudy %s" % __version__)
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")  # no command: the start page

    sp = sub.add_parser("start", help="open the start page in the browser, as diestudy alone does")
    sp.add_argument("folder", nargs="?", help="open the page with this folder of photographs chosen")
    sp.add_argument("--port", type=int, default=8764, help="port of the start page (default 8764)")
    sp.add_argument("--no-browser", action="store_true", help="print the address and leave the browser closed")

    sub.add_parser("shortcut", help="put a Die study icon on the desktop that opens the start page")

    st = sub.add_parser("study", help="find the dies in a folder of photographs, then open the review")
    st.add_argument("photos", help="folder of photographs, or a manifest CSV")
    st.add_argument("out", nargs="?", help="folder for the results (default PHOTOS_study)")
    st.add_argument("--reverse-first", action="store_true", help="photographs of both sides show the reverse on the left")
    st.add_argument("--no-review", action="store_true", help="stop after the report")
    st.add_argument("--port", type=int, default=8765, help="port of the review page (default 8765)")
    _run_args(st)

    rv = sub.add_parser("review", help="open the review of a finished study")
    rv.add_argument("out", help="folder of the study")
    rv.add_argument("--port", type=int, default=8765, help="port of the review page (default 8765)")
    rv.add_argument("--no-browser", action="store_true", help="print the address and leave the browser closed")
    rv.add_argument("--cache", help="the cache folder of the run, if it had one")

    idf = sub.add_parser("identify", help="match new coins to the dies of a labelled archive")
    idf.add_argument("reference", help="manifest of the archive, with the die of every coin")
    idf.add_argument("queries", help="manifest of the new coins")
    idf.add_argument("out", help="folder for the results")
    idf.add_argument("--top", type=int, default=5, help="dies listed per new coin (default 5)")
    idf.add_argument("--net", action="store_true", help="add the aligned-pair networks (needs torch and the weights)")
    idf.add_argument("--model", help="link model for every pair: greek, archive or a JSON file (default the photo and "
                     "print models)")
    idf.add_argument("--jobs", type=int, default=default_jobs(),
                     help="processor cores to use (default all but one)")
    idf.add_argument("--cache", help="folder for prepared images, to reuse them across runs")

    w = sub.add_parser("weights", help="check the trained networks, or download them with fetch")
    w.add_argument("action", nargs="?", choices=["status", "fetch"], default="status")
    w.add_argument("--url", help="address to download the weights (default this release's files on GitHub)")

    it = sub.add_parser("init", help="write the manifest of a folder of photographs, and stop")
    it.add_argument("photos", help="folder of photographs")
    it.add_argument("--out", help="folder for manifest.csv and split images (default PHOTOS_study)")
    it.add_argument("--prints", action="store_true", help="the images are catalogue plates or photocopies")
    it.add_argument("--reverse-first", action="store_true", help="photographs of both sides show the reverse on the left")

    r = sub.add_parser("run", help="run a die study on a manifest CSV, without the review")
    r.add_argument("manifest", help="manifest CSV with the columns image, coin and side")
    r.add_argument("out", help="folder for the results")
    _run_args(r)

    md = sub.add_parser("merge-decisions", help="combine the decisions of several reviewers")
    md.add_argument("out_json", help="file for the combined decisions")
    md.add_argument("inputs", nargs="+", help="decisions.json of each reviewer")

    e = sub.add_parser("estimate", help="count dies and estimate the original number of dies with a dies.csv")
    e.add_argument("dies", help="dies.csv of a study, or any CSV with the columns type, side and die")

    s = sub.add_parser("synth", help="write a small made-up study with known dies, to try the tool")
    s.add_argument("out", help="folder for the images and manifest")
    s.add_argument("--types", type=int, default=3, help="coin types (default 3)")
    s.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    s.add_argument("--label-share", type=float, default=1.0,
                   help="share of coins with their die in the manifest; the rest keep it in true_die only")

    n = sub.add_parser("ingest-nomisma", help="manifest of die-labelled coins in Nomisma (RRDP and others)")
    n.add_argument("out_csv", help="file for the manifest")
    n.add_argument("--die-prefix", help="only dies whose address starts with this, e.g. https://numismatics.org/rrdp/id/rrc-44")
    i = sub.add_parser("ingest-iiif", help="manifest rows for IIIF manifests, one address per line of a file")
    i.add_argument("urls_file", help="text file with one IIIF manifest address per line")
    i.add_argument("out_csv", help="file for the manifest")
    f = sub.add_parser("fetch", help="download the images of a manifest's image_url column, slowly")
    f.add_argument("manifest", help="manifest CSV with an image_url column")
    f.add_argument("out_dir", help="folder for the images")
    f.add_argument("--rate", type=float, default=1.0, help="downloads per second (default 1)")
    return ap


def _main(a):
    if a.cmd in (None, "start"):
        from . import start
        start.serve(port=getattr(a, "port", 8764), open_browser=not getattr(a, "no_browser", False),
                    folder=getattr(a, "folder", None))
    elif a.cmd == "shortcut":
        from . import start
        print("Double-click %s to open diestudy." % start.shortcut())
    elif a.cmd == "study":
        out = _study(a)
        if not a.no_review:
            from . import serve
            serve.serve(out, port=a.port, cache=a.cache, open_browser=True)
        else:
            print("Open the review with: diestudy review %s" % out)
    elif a.cmd == "review":
        from . import serve
        if not os.path.exists(os.path.join(a.out, "pairs.csv")):
            raise ValueError("%s is not a study folder. Give the folder diestudy study wrote, such as photos_study."
                             % a.out)
        serve.serve(a.out, port=a.port, cache=a.cache, open_browser=not a.no_browser)
    elif a.cmd == "weights":
        from . import weights
        if a.action == "fetch":
            weights.fetch(base_url=a.url)
        rows = weights.status()
        for e, path, ok in rows:
            print("%-9s %-22s %s" % ("ok" if ok else ("changed" if path else "missing"), e["file"], path or ""))
        print("Weights folder: %s" % weights.home())
        if not all(ok for _, _, ok in rows):
            print("Run diestudy weights fetch to download the missing or changed files.")
    elif a.cmd == "init":
        _init(a.photos, a.out or _default_out(a.photos), a.reverse_first, a.prints)
    elif a.cmd == "run":
        from . import start
        _summary(a.out, _run(a, a.manifest, a.out))
        start.remember(a.out, None)
        print("Open the review with: diestudy review %s" % a.out)
    elif a.cmd == "identify":
        from . import identify
        model, net = _model(a.model, a.net)
        info = identify.run(a.reference, a.queries, a.out, cache=a.cache, jobs=a.jobs, net=net, top=a.top,
                            link_model=model)
        print("%d of %d new coin sides matched to a known die." % (info["matched"], info["queries"]))
        print("Matches: %s" % os.path.join(a.out, "identify.csv"))
        print("Review: %s" % os.path.join(a.out, "review", "index.html"))
    elif a.cmd == "merge-decisions":
        from . import review
        merged, disputed = review.merge_decisions(a.inputs)
        review.write_decisions(a.out_json, merged)
        print("%d decisions merged. %d disputed pairs stay open:" % (len(merged), len(disputed)))
        for d in disputed[:50]:
            print("  %s and %s  same: %s  different: %s" % (d["a"], d["b"], ", ".join(d["same"]),
                                                          ", ".join(d["different"])))
    elif a.cmd == "estimate":
        from . import estimate
        d = pd.read_csv(a.dies)
        for (t, side), g in d.groupby(["type", "side"]):
            r = estimate.estimate(g.die.tolist())
            print("%s %s: %d coins, %d dies seen, %.0f dies estimated (%.0f to %.0f)" % (
                t, side, r["n"], r["d"], r["D_moment"], r["D_lo"], r["D_hi"]))
    elif a.cmd == "synth":
        _synth(a)
    else:
        _ingest(a)


def _synth(a):
    import numpy as np
    from . import prep, synth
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
    print("%d images and manifest.csv written to %s." % (len(rows), a.out))


def _ingest(a):
    from . import ingest
    if a.cmd == "ingest-nomisma":
        rows = list(ingest.nomisma_dies(a.die_prefix))
        pd.DataFrame(rows).to_csv(a.out_csv, index=False)
        print("%d coin sides written to %s." % (len(rows), a.out_csv))
    elif a.cmd == "ingest-iiif":
        rows = []
        for k, url in enumerate(l.strip() for l in open(a.urls_file) if l.strip()):
            for r in ingest.iiif_images(url):
                rows.append(dict(r, coin="m%04d" % k, manifest=url))
        pd.DataFrame(rows).to_csv(a.out_csv, index=False)
        print("%d images written to %s. Check the side column before a run." % (len(rows), a.out_csv))
    else:
        m = pd.read_csv(a.manifest)
        got = ingest.fetch(m.image_url.tolist(), a.out_dir, rate=a.rate)
        m["image"] = m.image_url.map(got)
        m.to_csv(a.manifest, index=False)
        print("%d of %d images downloaded." % (m.image.notna().sum(), len(m)))


def main(argv=None):
    a = _parser().parse_args(argv)
    if os.environ.get("DIESTUDY_DEBUG"):
        return _main(a)
    try:
        _main(a)
    except (ValueError, FileNotFoundError) as e:
        msg = "Cannot find %s." % e.filename if isinstance(e, FileNotFoundError) and e.filename else e
        sys.stderr.write("diestudy: %s\n" % msg)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.stderr.write("Stopped.\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
