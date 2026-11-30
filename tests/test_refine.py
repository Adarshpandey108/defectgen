import cv2
import numpy as np
import pytest

from defectgen.config import load_config
from defectgen.data.refine import (
    ACCEPTED,
    EMPTY_LABEL,
    LEAK,
    TOO_LITTLE_CHANGE,
    RefineParams,
    change_map,
    changed_pixels,
    close_kernel,
    composite,
    fill_holes,
    judge,
    keep_large,
    leak_fraction,
    refine_label,
)

P = RefineParams(
    diff_threshold=0.08,
    blur_px=1,
    min_changed_fraction=0.15,
    max_leak_fraction=0.02,
    leak_margin_px=2,
    leak_blur_px=1,
    min_label_area_px=5,
    feather_px=5,
    close_frac=0.25,
)


def _clean() -> np.ndarray:
    return np.full((40, 40, 3), 120, np.uint8)


def _square(a: int, b: int) -> np.ndarray:
    m = np.zeros((40, 40), bool)
    m[a:b, a:b] = True
    return m


def test_params_from_config():
    p = RefineParams.from_config(load_config("generate"))
    assert p.diff_threshold == pytest.approx(0.08)


def test_change_map_range_and_shape_check():
    a, b = _clean(), _clean()
    b[0, 0] = (120, 120, 255)
    cm = change_map(a, b, 1)
    assert cm.shape == (40, 40) and cm.max() == pytest.approx(135 / 255)
    with pytest.raises(ValueError):
        change_map(a, b[:10], 1)


def test_composite_never_touches_pixels_outside_region():
    clean, painted = _clean(), np.zeros((40, 40, 3), np.uint8)
    region = _square(10, 30)
    out = composite(clean, painted, region, feather_px=5)
    assert np.array_equal(out[~region], clean[~region])
    assert (out[18:22, 18:22] == 0).all()  # centre fully painted
    assert 0 < out[10, 20, 0] < 120  # soft edge inside the region


def test_refine_label_is_what_changed_inside_region():
    clean = _clean()
    result = clean.copy()
    result[15:25, 15:25] = 20  # painted defect, smaller than the region
    result[0:3, 0:3] = 20  # change outside the region: ignored
    label = refine_label(clean, result, _square(10, 30), P)
    assert label[15:25, 15:25].all()
    assert label.sum() == 100


def test_keep_large_and_fill_holes():
    m = np.zeros((20, 20), bool)
    m[1, 1] = True
    m[5:15, 5:15] = True
    m[9, 9] = False
    assert not keep_large(m, 5)[1, 1]
    assert fill_holes(keep_large(m, 5))[9, 9]


def test_leak_fraction_detects_global_change_only():
    clean, region = _clean(), _square(10, 30)
    inside_only = clean.copy()
    inside_only[region] = 0
    assert leak_fraction(clean, inside_only, region, P) == 0.0
    shifted = (clean.astype(int) + 40).astype(np.uint8)
    assert leak_fraction(clean, shifted, region, P) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "label_area,leak,reason",
    [(64, 0.0, ACCEPTED), (4, 0.0, TOO_LITTLE_CHANGE), (64, 0.5, LEAK)],
)
def test_judge(label_area, leak, reason):
    mask = _square(16, 24)  # 64 px
    label = np.zeros_like(mask)
    label.flat[np.flatnonzero(mask)[:label_area]] = True
    d = judge(label, label, mask, leak, P)
    assert d.reason == reason and d.accepted == (reason == ACCEPTED)


def test_judge_rejects_tiny_label_even_if_mask_was_tiny():
    mask = np.zeros((40, 40), bool)
    mask[0, 0:3] = True
    d = judge(mask.copy(), mask.copy(), mask, 0.0, P)
    assert d.reason == EMPTY_LABEL


def test_refine_label_merges_scattered_specks_into_one_shape():
    """Faint defects change pixels in specks; the label must be one solid shape, not fragments."""
    clean = _clean()
    result = clean.copy()
    for y in range(12, 28, 4):  # 2x2 specks on a 4 px grid, 2 px gaps
        for x in range(12, 28, 4):
            result[y : y + 2, x : x + 2] = 20
    region = _square(10, 30)
    raw = changed_pixels(clean, result, region, P)
    label = refine_label(clean, result, region, P)

    n_raw = cv2.connectedComponents(raw.astype(np.uint8))[0] - 1
    n_label = cv2.connectedComponents(label.astype(np.uint8))[0] - 1
    assert n_raw == 16 and n_label == 1
    assert label[13:25, 12:26].all() and not (label & ~region).any()


def test_close_kernel_scales_with_region_and_is_odd():
    small, big = _square(18, 22), _square(0, 40)
    assert close_kernel(small, 0.25) == 5  # floor
    k = close_kernel(big, 0.25)
    assert k % 2 == 1 and k > 5


def test_judge_counts_raw_change_not_smoothed_label():
    """Smoothing must not rescue a weak sample: a full label over few changed pixels is rejected."""
    mask = _square(16, 24)
    changed = np.zeros_like(mask)
    changed[16, 16:20] = True  # 4 of 64 mask px changed
    d = judge(mask.copy(), changed, mask, 0.0, P)
    assert d.reason == TOO_LITTLE_CHANGE
