"""The look of every page and figure diestudy writes: IBM Plex type (bundled, SIL Open Font License, static/fonts),
square corners, thin rules and one palette. Pages written to disk copy the fonts beside them (assets/fonts), and the
review server sends them itself, so nothing is fetched from the internet."""
import os
import shutil

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "fonts")
FONTS = (("IBM Plex Sans", 400, "ibm-plex-sans-latin-400-normal.woff2", "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,"
          "U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215"),
         ("IBM Plex Sans", 400, "ibm-plex-sans-latin-ext-400-normal.woff2", "U+0100-024F,U+0259,U+1E00-1EFF,U+20A0-20AB,"
          "U+20AD-20CF,U+2113,U+2C60-2C7F,U+A720-A7FF"),
         ("IBM Plex Sans", 600, "ibm-plex-sans-latin-600-normal.woff2", "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,"
          "U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215"),
         ("IBM Plex Sans", 600, "ibm-plex-sans-latin-ext-600-normal.woff2", "U+0100-024F,U+0259,U+1E00-1EFF,U+20A0-20AB,"
          "U+20AD-20CF,U+2113,U+2C60-2C7F,U+A720-A7FF"),
         ("IBM Plex Mono", 400, "ibm-plex-mono-latin-400-normal.woff2", "U+0000-00FF,U+2000-206F,U+2212"))

INK, MUTE, RULE, PAPER = "#1c1b19", "#6e6a62", "#dcd8cf", "#fbfaf7"
OBVERSE, REVERSE = "#2f5d8a", "#c2711a"  # blue and orange: apart for every common colour vision
SAME, DIFFERENT = "#2e7d4f", "#b3261e"  # always beside a word, never colour alone
FONT_STACK = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif'


def font_faces(prefix):
    """@font-face rules with each file at prefix + name (a URL path or a relative folder)."""
    return "".join("@font-face{font-family:'%s';font-style:normal;font-weight:%d;font-display:swap;"
                   "src:url(%s%s) format('woff2');unicode-range:%s}" % (fam, w, prefix, f, rng)
                   for fam, w, f, rng in FONTS)


def copy_fonts(out_dir):
    """Copy the fonts and their licence to OUT/assets/fonts for the pages written there."""
    dest = os.path.join(out_dir, "assets", "fonts")
    os.makedirs(dest, exist_ok=True)
    for name in [f for _, _, f, _ in FONTS] + ["OFL.txt"]:
        src = os.path.join(FONT_DIR, name)
        if not os.path.exists(os.path.join(dest, name)) or os.path.getsize(src) != os.path.getsize(
                os.path.join(dest, name)):
            shutil.copyfile(src, os.path.join(dest, name))
    return "assets/fonts/"


BASE = """
:root{--paper:%(paper)s;--panel:#ffffff;--ink:%(ink)s;--mute:%(mute)s;--rule:%(rule)s;--acc:%(obv)s;--obv:%(obv)s;
--rev:%(rev)s;--same:%(same)s;--diff:%(diff)s}
@media (prefers-color-scheme:dark){:root{--paper:#141413;--panel:#1b1b19;--ink:#ecebe7;--mute:#a29e95;--rule:#383631;
--acc:#8fb4dc;--obv:#8fb4dc;--rev:#e9a15a;--same:#74c493;--diff:#ef7f73}}
*,*::before,*::after{box-sizing:border-box;border-radius:0!important}
html{text-rendering:geometricPrecision;-webkit-font-smoothing:antialiased}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 %(stack)s}
h1{font-size:26px;font-weight:600;letter-spacing:-.01em;line-height:1.2;margin:0}
h2{font-size:12px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--mute);margin:44px 0 14px;
padding-bottom:8px;border-bottom:1px solid var(--rule)}
h3{font-size:15px;font-weight:600;margin:24px 0 8px}
p{max-width:72ch}
a{color:var(--acc);text-decoration-thickness:1px;text-underline-offset:3px}
code,kbd,.mono{font-family:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;font-size:.9em}
table{border-collapse:collapse;width:100%%;font-variant-numeric:tabular-nums;font-size:14px}
th{font-size:12px;font-weight:600;color:var(--mute);text-align:right;padding:8px 10px;border-bottom:1px solid var(--ink);
vertical-align:bottom}
td{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right}
th:first-child,td:first-child{text-align:left}
button,select{font:inherit;font-size:14px;color:var(--ink);background:transparent;border:1px solid var(--ink);
padding:7px 14px;cursor:pointer}
select{padding:6px 8px;background:var(--paper)}
button:hover{background:var(--ink);color:var(--paper)}
button kbd{margin-left:10px;color:var(--mute);font-size:12px}
button:hover kbd{color:inherit}
button.same{border-color:var(--same);color:var(--same)} button.same:hover{background:var(--same);color:#fff}
button.diff{border-color:var(--diff);color:var(--diff)} button.diff:hover{background:var(--diff);color:#fff}
button.quiet{border-color:var(--rule);color:var(--mute)}
.mute{color:var(--mute)}
.stats{display:flex;flex-wrap:wrap;gap:0;margin:28px 0 8px;border-top:1px solid var(--ink)}
.stat{flex:1 1 160px;padding:14px 18px 10px 0;margin-right:18px;border-bottom:1px solid var(--rule)}
.stat b{display:block;font-size:34px;font-weight:600;letter-spacing:-.02em;line-height:1.1;font-variant-numeric:tabular-nums}
.stat span{font-size:13px;color:var(--mute)}
.coin{display:block;width:100%%;aspect-ratio:1;object-fit:cover;background:var(--panel)}
.plate{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:10px}
.plate figure{margin:0}
.plate figcaption{font-size:11px;color:var(--mute);margin-top:4px;overflow-wrap:anywhere}
.plate figure.weak img{outline:2px solid var(--diff);outline-offset:2px}
"""


def css():
    return BASE % {"paper": PAPER, "ink": INK, "mute": MUTE, "rule": RULE, "obv": OBVERSE, "rev": REVERSE, "same": SAME,
                   "diff": DIFFERENT, "stack": FONT_STACK}


def matplotlib_style():
    """rcParams for the report's figures: Plex if installed, else the default sans; thin ink axes."""
    return {"font.family": "sans-serif", "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"], "font.size": 9,
            "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.8,
            "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "svg.fonttype": "none"}
