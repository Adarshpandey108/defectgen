import copy
from pathlib import Path

import numpy as np
import pytest

from defectgen.config import load_config
from defectgen.data.download import category_root
from defectgen.data.lora_examples import (
    AugmentParams,
    LoraLeakageError,
    clean_images,
    crop_window,
    defect_center,
    dilate,
    flip_rotate,
    make_sampling_input,
    make_training_example,
    prompt_for,
    resize_pair,
    training_pairs,
)
from defectgen.data.splits import build_splits

PARAMS = AugmentParams(
    resolution=64,
    crop_px_range=(40, 56),
    center_jitter=0.25,
    hflip=True,
    vflip=True,
    rot90=True,
    mask_dilate_px=1,
)


@pytest.fixture
def lora_cfg() -> dict:
    return load_config("lora")


@pytest.fixture
def setup(fake_mvtec: Path, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    return root, build_splits(root, data_cfg)


def _defect(h=128, w=128, box=(50, 70, 60, 90)) -> tuple[np.ndarray, np.ndarray]:
    image = np.full((h, w, 3), 100, np.uint8)
    mask = np.zeros((h, w), bool)
    y0, y1, x0, x1 = box
    mask[y0:y1, x0:x1] = True
    image[mask] = (0, 0, 255)
    return image, mask


def test_params_from_config(lora_cfg):
    p = AugmentParams.from_config(lora_cfg)
    assert p.resolution == 512
    assert p.crop_px_range[0] <= p.crop_px_range[1]


@pytest.mark.parametrize("k", ["3", "5", "all"])
def test_training_pairs_are_exactly_the_k_subset(setup, k):
    root, splits = setup
    pairs = training_pairs(splits, root, "glue", k)
    assert [p.relative_to(root).as_posix() for p, _ in pairs] == splits["k_subsets"][k]["glue"]
    assert all(m.is_file() and "ground_truth/glue" in m.as_posix() for _, m in pairs)


def test_training_pairs_never_touch_val_or_test(setup):
    root, splits = setup
    eval_imgs = set(splits["val"]["cut"]) | set(splits["test"]["cut"])
    used = {p.relative_to(root).as_posix() for p, _ in training_pairs(splits, root, "cut", "all")}
    assert not used & eval_imgs


def test_training_pairs_reject_tampered_k_subset(setup):
    root, splits = setup
    bad = copy.deepcopy(splits)
    bad["k_subsets"]["3"]["poke"][0] = bad["test"]["poke"][0]
    with pytest.raises(LoraLeakageError):
        training_pairs(bad, root, "poke", "3")


def test_clean_images_only_train_good(setup):
    root, splits = setup
    assert all("train/good" in p.as_posix() for p in clean_images(splits, root))
    bad = copy.deepcopy(splits)
    bad["train_good"].append("test/good/000.png")
    with pytest.raises(LoraLeakageError):
        clean_images(bad, root)


def test_crop_window_stays_inside_and_near_center():
    rng = np.random.default_rng(0)
    for _ in range(50):
        top, left = crop_window((100, 120), (5.0, 115.0), 40, 0.25, rng)
        assert 0 <= top <= 60 and 0 <= left <= 80
    top, left = crop_window((100, 100), (50.0, 50.0), 40, 0.0, rng)
    assert (top, left) == (30, 30)


def test_crop_window_clamps_crop_larger_than_image():
    assert crop_window((30, 30), (15.0, 15.0), 64, 0.0, np.random.default_rng(0)) == (0, 0)


def test_defect_center():
    _, mask = _defect(box=(10, 20, 30, 40))
    assert defect_center(mask) == (14.5, 34.5)
    with pytest.raises(ValueError):
        defect_center(np.zeros((4, 4), bool))


def test_flip_rotate_keeps_image_and_mask_aligned():
    image, mask = _defect()
    rng = np.random.default_rng(3)
    for _ in range(10):
        img, msk = flip_rotate(image, mask, rng, PARAMS)
        assert (img[msk] == (0, 0, 255)).all()
        assert msk.sum() == mask.sum()


def test_dilate_grows_mask():
    _, mask = _defect()
    assert dilate(mask, 2).sum() > mask.sum()
    assert (dilate(mask, 0) == mask).all()


def test_resize_pair_shapes():
    img, msk = resize_pair(*_defect(), size=32)
    assert img.shape == (32, 32, 3) and msk.shape == (32, 32) and msk.dtype == bool


def test_training_example_contains_defect_and_is_seeded():
    image, mask = _defect()
    for seed in range(10):
        img, msk = make_training_example(image, mask, np.random.default_rng(seed), PARAMS)
        assert img.shape == (64, 64, 3) and msk.shape == (64, 64)
        assert msk.any()
        assert (img[msk] == (0, 0, 255)).mean() > 0.3  # mask covers the red defect
    a = make_training_example(image, mask, np.random.default_rng(5), PARAMS)
    b = make_training_example(image, mask, np.random.default_rng(5), PARAMS)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_sampling_input_uses_clean_pixels_and_train_mask_shape():
    _, mask = _defect()
    clean = np.full((128, 128, 3), 77, np.uint8)
    crop, msk = make_sampling_input(clean, mask, np.random.default_rng(0), PARAMS)
    assert crop.shape == (64, 64, 3) and (crop == 77).all()
    assert msk.any() and msk.shape == (64, 64)


def test_prompt_template_and_override(lora_cfg):
    assert prompt_for(lora_cfg, "glue") == "a photo of leather with sks glue defect"
    cfg = {**lora_cfg, "prompts": {"glue": "custom"}}
    assert prompt_for(cfg, "glue") == "custom"
    assert prompt_for(cfg, "cut") == "a photo of leather with sks cut defect"
