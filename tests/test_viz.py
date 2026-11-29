import numpy as np
import pytest

from defectgen.viz import make_grid, overlay_mask, to_bgr


def test_to_bgr_handles_gray_and_bool():
    assert to_bgr(np.zeros((4, 4), np.uint8)).shape == (4, 4, 3)
    out = to_bgr(np.ones((4, 4), bool))
    assert out.dtype == np.uint8 and (out == 255).all()


def test_overlay_mask_draws_outline_without_touching_input():
    image = np.zeros((20, 20, 3), np.uint8)
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    out = overlay_mask(image, mask, color=(0, 255, 0), thickness=1)
    assert (out[..., 1] == 255).any()
    assert (image == 0).all()


def test_make_grid_shape():
    tiles = [np.zeros((10, 10, 3), np.uint8)] * 5 + [np.ones((7, 9), bool)]
    grid = make_grid(tiles, cols=4, tile=8, pad=2)
    assert grid.shape == (2 * 10 + 2, 4 * 10 + 2, 3)


@pytest.mark.parametrize("kwargs", [{"images": [], "cols": 2, "tile": 4}, {"cols": 0, "tile": 4}])
def test_make_grid_rejects_bad_input(kwargs):
    kwargs.setdefault("images", [np.zeros((2, 2), np.uint8)])
    with pytest.raises(ValueError):
        make_grid(**kwargs)
