"""Coin finding, quality flags with planted faults, and the Nomisma export."""
import os
import numpy as np
import pandas as pd
from rdflib import Graph, Namespace
from rdflib.namespace import RDF

from diestudy import export, prep


def _disc(size, cx, cy, r, bg, fg):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), bg, np.uint8)
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = fg
    rng = np.random.default_rng(0)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_locate_on_dark_and_light_backgrounds():
    for bg, fg in ((20, 170), (230, 90)):
        img = _disc(600, 280, 330, 210, bg, fg)
        cx, cy, r, method, _ = prep.locate_coin(img)
        assert method == "otsu"
        assert abs(cx - 280) < 8 and abs(cy - 330) < 8 and abs(r - 210) < 0.05 * 210


def test_handwriting_touching_the_coin_is_peeled_off():
    """Planted fault from archive scans: a pen note touching the coin must not move the coin's centre or size."""
    import cv2
    img = _disc(600, 300, 300, 200, 230, 90)
    cv2.line(img, (480, 300), (590, 120), 90, 18)       # a thick stroke attached to the coin edge
    cv2.putText(img, "3.97", (420, 560), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 90, 12)
    cx, cy, r, method, _ = prep.locate_coin(img)
    assert abs(cx - 300) < 10 and abs(cy - 300) < 10 and abs(r - 200) < 0.06 * 200, (cx, cy, r, method)


def test_blank_image_is_flagged():
    blank = np.full((400, 400), 128, np.uint8)
    P = prep.prepare(blank)
    assert "coin_not_found" in P.quality["flags"] or "low_contrast" in P.quality["flags"]


def test_small_image_is_flagged():
    P = prep.prepare(_disc(120, 60, 60, 50, 20, 170))
    assert "low_resolution" in P.quality["flags"]


def test_nomisma_export_encodes_real_type_names():
    """Planted fault from a real run: die ids built from type names with spaces, dots and commas."""
    coins = pd.DataFrame({"coin": ["18200001", "x y"], "side": ["obv", "rev"],
                          "die": ["Isaac I. Comnenos, Histamenon-obv-0", "Isaac I. Comnenos, Histamenon-rev-3"]})
    ttl = export.nomisma_turtle(coins, "https://example.org/die", "https://example.org/study")
    g = Graph().parse(data=ttl, format="turtle")
    dies = {str(o) for s, p, o in g.triples((None, RDF.value, None))}
    assert "https://example.org/die/Isaac%20I.%20Comnenos%2C%20Histamenon-obv-0" in dies


def test_nomisma_export_roundtrip():
    coins = pd.DataFrame({"coin": ["c1", "c2", "c3"], "side": ["obv", "obv", "rev"], "die": ["d1", "d1", "r1"],
                          "reviewed": [True, False, False], "p_min": [0.9, 0.9, np.nan]})
    ttl = export.nomisma_turtle(coins, "https://example.org/die", "https://example.org/study",
                                editor_uri="https://example.org/editor/petr")
    g = Graph().parse(data=ttl, format="turtle")
    NMO = Namespace("http://nomisma.org/ontology#")
    dies = {str(o) for s, p, o in g.triples((None, RDF.value, None))}
    assert dies == {"https://example.org/die/d1", "https://example.org/die/r1"}
    assert len(list(g.triples((None, NMO.hasObverse, None)))) == 2
    assert len(list(g.triples((None, NMO.hasReverse, None)))) == 1


def test_images_with_non_ascii_paths_round_trip(tmp_path):
    """cv2.imread and cv2.imwrite fail on such paths on Windows; the helpers read and write the bytes themselves."""
    import numpy as np
    from diestudy import prep
    d = tmp_path / "Münzkabinett_médailles"
    d.mkdir()
    img = (np.arange(64 * 64) % 251).astype(np.uint8).reshape(64, 64)
    prep.save_image(str(d / "pièce_obv.png"), img)
    assert (prep.load_gray(str(d / "pièce_obv.png")) == img).all()


def test_cache_key_follows_content():
    """A photograph replaced under the same name gets a new key; an identical copy elsewhere keeps its key."""
    import shutil
    import tempfile
    from diestudy import batch
    d = tempfile.mkdtemp()
    a, b = os.path.join(d, "coin_obv.jpg"), os.path.join(d, "copy_obv.jpg")
    open(a, "wb").write(b"first version")
    k1 = batch.cache_key(a)
    shutil.copy(a, b)
    assert batch.cache_key(b) == k1 and batch.cache_key(a, "print") != k1
    open(a, "wb").write(b"second version")
    assert batch.cache_key(a) != k1


def test_plates_outline_a_coin_by_its_best_link(tmp_path, monkeypatch):
    """A die chained a-b-c has a weak a-c link. Each coin joins by its best link, so only a coin whose best link is
    below 0.7 gets the red outline. Control: outlining by the weakest link (the old rule) marks every coin."""
    P = prep.Prepared(np.zeros((40, 40), np.uint8), None, None, (20, 20, 18), "test", {})
    monkeypatch.setattr(export.batch, "load", lambda cache, key: (P, None))
    coins = pd.DataFrame({"coin": ["a", "b", "c", "d"], "side": "obv", "die": "T O1",
                          "p_min": [0.1, 0.1, 0.1, 0.1], "p_best": [0.95, 0.95, 0.95, 0.6]})
    page = open(export.plates(coins, {(c, "obv"): c for c in coins.coin}, "", str(tmp_path), "T")).read()
    assert page.count('<figure class="weak">') == 1 and "link 0.60" in page and "link 0.10" not in page
    assert "T, obverse die O1" in page
    old = coins.assign(p_best=coins.p_min)
    page = open(export.plates(old, {(c, "obv"): c for c in old.coin}, "", str(tmp_path), "T")).read()
    assert page.count('<figure class="weak">') == 4
