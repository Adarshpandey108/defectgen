import cv2
import numpy as np
import pytest

from defectgen.config import load_config
from defectgen.data.masks import (
    AUGMENTED,
    BLOB,
    MaskParams,
    equivalent_diameter,
    place,
    random_blob,
    rotate_scale,
    sample_mask,
    trim,
)

PARAMS = MaskParams(
    augmented_share=0.7,
    rotate_deg=(0, 360),
    scale_range=(0.7, 1.3),
    blob_vertices=(6, 12),
    blob_roughness=0.35,
    blob_max_aspect=2.5,
    margin_px=4,
)


def _ellipse(h: int = 64, w: int = 64, axes: tuple[int, int] = (12, 5)) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), axes, 30, 0, 360, 255, -1)
    return m > 0


def test_params_from_config():
    p = MaskParams.from_config(load_config("generate"))
    assert p.augmented_share == pytest.approx(0.7)
    assert p.scale_range == (0.7, 1.3)


def test_trim_crops_to_foreground():
    m = np.zeros((20, 20), bool)
    m[5:8, 10:15] = True
    assert trim(m).shape == (3, 5) and trim(m).all()
    with pytest.raises(ValueError):
        trim(np.zeros((4, 4), bool))


def test_rotate_scale_keeps_area_roughly():
    patch = trim(_ellipse())
    out = rotate_scale(patch, 45, 1.0)
    assert out.sum() == pytest.approx(patch.sum(), rel=0.15)
    assert rotate_scale(patch, 0, 2.0).sum() == pytest.approx(4 * patch.sum(), rel=0.15)


def test_blob_matches_target_area():
    rng = np.random.default_rng(0)
    for d in (10.0, 30.0, 80.0):
        blob = random_blob(rng, d, (6, 12), 0.35, 2.5)
        assert equivalent_diameter(blob) == pytest.approx(d, rel=0.3)


def test_place_stays_inside_margin_and_shrinks_big_patches():
    rng = np.random.default_rng(1)
    for _ in range(20):
        out = place(np.ones((10, 30), bool), 48, rng, margin=4)
        ys, xs = np.nonzero(out)
        assert ys.min() >= 4 and xs.min() >= 4 and ys.max() < 44 and xs.max() < 44
    big = place(np.ones((100, 50), bool), 48, rng, margin=4)
    assert big.shape == (48, 48) and big.any()


def test_sample_mask_uses_only_given_train_masks_and_both_kinds():
    rng = np.random.default_rng(2)
    train = [_ellipse(axes=(12, 5)), _ellipse(axes=(6, 6))]
    kinds, idxs = set(), set()
    for _ in range(60):
        mask, kind, idx = sample_mask(train, 56, rng, PARAMS)
        assert mask.shape == (56, 56) and mask.any()
        kinds.add(kind)
        idxs.add(idx)
    assert kinds == {AUGMENTED, BLOB}
    assert idxs == {0, 1}


def test_sample_mask_is_seeded():
    train = [_ellipse()]
    a = sample_mask(train, 56, np.random.default_rng(5), PARAMS)[0]
    b = sample_mask(train, 56, np.random.default_rng(5), PARAMS)[0]
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        sample_mask([], 56, np.random.default_rng(0), PARAMS)


def test_rotate_scale_shrinks_long_thin_patch():
    patch = np.ones((194, 71), bool)  # real case: a tall cut mask scaled down
    out = rotate_scale(patch, 10, 0.7)
    assert out.sum() == pytest.approx(patch.sum() * 0.49, rel=0.15)
