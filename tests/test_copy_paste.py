from pathlib import Path

import cv2
import numpy as np
import pytest

from defectgen.data.copy_paste import (
    CopyPasteParams,
    augment_patch,
    extract_patch,
    generate_copy_paste,
    make_one,
    paste_patch,
)
from defectgen.data.to_yolo import read_mask

PARAMS = CopyPasteParams(scale_range=(0.8, 1.2), margin_px=2, feather_px=5, max_tries=5)


def _defect() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((64, 64, 3), 100, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:30, 25:40] = True
    image[mask] = (0, 0, 255)
    return image, mask


def test_params_from_config(detector_cfg):
    params = CopyPasteParams.from_config(detector_cfg)
    assert params.feather_px % 2 == 1
    assert params.scale_range[0] <= params.scale_range[1]


def test_extract_patch_crops_bbox_plus_margin():
    image, mask = _defect()
    patch, pmask = extract_patch(image, mask, margin_px=2)
    assert pmask.shape == (14, 19) and patch.shape[:2] == (14, 19)
    assert pmask.sum() == mask.sum()


def test_extract_patch_empty_mask_raises():
    with pytest.raises(ValueError):
        extract_patch(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), bool), 1)


def test_augment_patch_fits_target():
    image, mask = _defect()
    patch, pmask = extract_patch(image, mask, 2)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, m = augment_patch(patch, pmask, rng, (3.0, 4.0), (40, 40))
        assert p.shape[:2] == m.shape and m.shape[0] <= 40 and m.shape[1] <= 40
        assert m.any()


def test_paste_patch_mask_location_and_pixels():
    clean = np.full((50, 50, 3), 100, dtype=np.uint8)
    patch = np.full((10, 10, 3), 255, dtype=np.uint8)
    pmask = np.ones((10, 10), dtype=bool)
    out, full = paste_patch(clean, patch, pmask, top=5, left=7, feather_px=1)
    assert full.sum() == 100 and full[5:15, 7:17].all()
    assert (out[5:15, 7:17] == 255).all()
    assert (out[30:, 30:] == 100).all()


def test_make_one_changes_only_near_mask():
    image, mask = _defect()
    clean = np.full((64, 64, 3), 100, dtype=np.uint8)
    out, full = make_one(image, mask, clean, np.random.default_rng(1), PARAMS)
    assert full.any()
    changed = np.abs(out.astype(int) - clean.astype(int)).sum(-1) > 0
    near = cv2.dilate(full.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert not (changed & ~near).any()


def test_generate_copy_paste_writes_pairs(tmp_path: Path):
    image, mask = _defect()
    cv2.imwrite(str(tmp_path / "d.png"), image)
    cv2.imwrite(str(tmp_path / "d_mask.png"), mask.astype(np.uint8) * 255)
    cv2.imwrite(str(tmp_path / "clean.png"), np.full((64, 64, 3), 100, dtype=np.uint8))
    out = tmp_path / "cp"
    written = generate_copy_paste(
        {"glue": [(tmp_path / "d.png", tmp_path / "d_mask.png")]},
        [tmp_path / "clean.png"],
        per_type=5,
        out_dir=out,
        seed=0,
        params=PARAMS,
    )
    assert written == {"glue": 5}
    images = sorted((out / "glue" / "images").glob("*.png"))
    assert len(images) == 5
    for img in images:
        assert read_mask(out / "glue" / "masks" / img.name).any()


def test_generate_copy_paste_is_seeded(tmp_path: Path):
    image, mask = _defect()
    cv2.imwrite(str(tmp_path / "d.png"), image)
    cv2.imwrite(str(tmp_path / "d_mask.png"), mask.astype(np.uint8) * 255)
    cv2.imwrite(str(tmp_path / "clean.png"), np.full((64, 64, 3), 100, dtype=np.uint8))
    src = {"cut": [(tmp_path / "d.png", tmp_path / "d_mask.png")]}
    for name in ("a", "b"):
        generate_copy_paste(src, [tmp_path / "clean.png"], 3, tmp_path / name, 7, PARAMS)
    for f in (tmp_path / "a" / "cut" / "masks").glob("*.png"):
        assert (read_mask(f) == read_mask(tmp_path / "b" / "cut" / "masks" / f.name)).all()


def test_generate_copy_paste_requires_sources(tmp_path: Path):
    with pytest.raises(ValueError):
        generate_copy_paste({"glue": []}, [tmp_path / "c.png"], 1, tmp_path, 0, PARAMS)
