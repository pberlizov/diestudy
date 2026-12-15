"""XFeat correspondences with the bundled network (skipped without torch)."""
import cv2
import numpy as np
import pytest

pytest.importorskip("torch")

from diestudy import deep, prep, synth  # noqa: E402


def test_xfeat_aligns_a_turned_rescaled_copy_and_not_another_die():
    rng = np.random.default_rng(7)
    typ = synth.make_type(rng)
    die, other = synth.make_die(typ, rng), synth.make_die(typ, rng)
    A = prep.prepare(synth.photograph(synth.strike(die, rng, wear=0.2), rng, out_size=520))
    C = prep.prepare(synth.photograph(synth.strike(other, rng, wear=0.2), rng, out_size=520))
    R = cv2.getRotationMatrix2D((256, 256), -30.0, 1.2)
    Bimg = cv2.warpAffine(A.image, R, (512, 512), borderValue=int(np.median(A.image)))
    B = prep.Prepared(Bimg, A.mask, A.silhouette, A.circle, "test", {})
    fa, fb, fc = deep.features(A), deep.features(B), deep.features(C)
    ab = deep.pair_features(A, B, fa, fb)
    ac = deep.pair_features(A, C, fa, fc)
    assert ab["xf_inliers"] > 40 and ab["xf_hp_ncc"] > 0.5, ab
    # another die of the type shares the design layout, so some points agree; fine detail does not
    assert ac["xf_inliers"] < ab["xf_inliers"] / 2 and ac["xf_hp_ncc"] < ab["xf_hp_ncc"] - 0.3, (ab, ac)


def test_bundled_weights_are_checked(tmp_path):
    from diestudy import xfeat
    bad = tmp_path / "xfeat.pt"
    bad.write_bytes(b"not the weights")
    with pytest.raises(RuntimeError, match="checksum"):
        xfeat.XFeat(weights=str(bad))
