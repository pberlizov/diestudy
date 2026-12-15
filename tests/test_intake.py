import cv2
import numpy as np

from diestudy import intake, synth


def _coin_photo(rng, size=300):
    return synth.photograph(synth.strike(synth.make_die(synth.make_type(rng), rng), rng, wear=0.2), rng,
                            out_size=size, dark_bg=False)


def test_side_tokens():
    assert intake.side_of("RRC385_4_obv") == ("RRC385_4", "obv")
    assert intake.side_of("lot 123 - Rev") == ("lot_123", "rev")
    assert intake.side_of("c7.a") == ("c7", "obv")
    assert intake.side_of("plate3") == ("plate3", None)


def test_split_pair_cuts_in_the_gap_between_two_coins():
    rng = np.random.default_rng(0)
    left, right = _coin_photo(rng, 280), _coin_photo(rng, 220)
    canvas = np.full((300, 640), 225, np.uint8)
    canvas[10:290, 0:280] = left
    canvas[40:260, 400:620] = right  # off-centre: the gap is 280 to 400, the middle at 320
    a, b = intake.split_pair(canvas)
    fg = (np.abs(canvas.astype(int) - 225) > 20).sum(axis=0)
    cut = a.shape[1]
    assert a.shape[1] + b.shape[1] == 640 and fg[cut] == 0  # the cut runs through background only
    assert fg[:cut].sum() > 1000 and fg[cut:].sum() > 1000  # one coin on each side
    assert intake.split_pair(left) is None  # one coin: not split


def test_scan_reads_names_folders_and_two_coin_photographs(tmp_path):
    rng = np.random.default_rng(1)
    (tmp_path / "TypeA").mkdir()
    (tmp_path / "TypeB").mkdir()
    for name in ("c1_obv.png", "c1_rev.png", "c2-o.png", "c2-r.png"):
        cv2.imwrite(str(tmp_path / "TypeA" / name), _coin_photo(rng))
    pair = np.full((300, 640), 225, np.uint8)
    pair[10:290, 10:290] = _coin_photo(rng, 280)
    pair[10:290, 350:630] = _coin_photo(rng, 280)
    cv2.imwrite(str(tmp_path / "TypeB" / "sale12 lot 4.png"), pair)
    cv2.imwrite(str(tmp_path / "TypeB" / "mystery.png"), _coin_photo(rng))
    (tmp_path / "TypeB" / "notes.txt").write_text("not an image")
    m, problems = intake.scan(str(tmp_path), str(tmp_path / "out"))
    assert len(m) == 6
    assert sorted(m[m.type == "TypeA"].coin.unique()) == ["TypeA/c1", "TypeA/c2"]
    two = m[m.type == "TypeB"]
    assert sorted(two.side) == ["obv", "rev"] and two.coin.nunique() == 1
    assert [p for p, why in problems] == [str(tmp_path / "TypeB" / "mystery.png")]
