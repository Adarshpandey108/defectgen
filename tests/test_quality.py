import numpy as np

from defectgen.data.download import category_root
from defectgen.data.splits import build_splits
from defectgen.eval.quality import defect_crop, held_out_real, sample_grid, set_pairs


def test_defect_crop_centres_and_clamps():
    image = np.arange(100 * 100 * 3, dtype=np.uint32).reshape(100, 100, 3)
    mask = np.zeros((100, 100), bool)
    mask[48:52, 48:52] = True
    crop = defect_crop(image, mask, 20)
    assert crop.shape[:2] == (20, 20)
    assert (crop == image[40:60, 40:60]).all()
    mask[:] = False
    mask[0:2, 98:100] = True  # corner: crop must stay inside the image
    assert defect_crop(image, mask, 20).shape[:2] == (20, 20)
    assert defect_crop(image, mask, 500).shape[:2] == (100, 100)


def test_held_out_real_is_only_val_and_test_of_that_type(fake_mvtec, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    splits = build_splits(root, data_cfg)
    pairs = held_out_real(splits, root, "cut")
    expected = {root / p for s in ("val", "test") for p in splits[s]["cut"]}
    assert {img for img, _ in pairs} == expected
    assert all(m.name.endswith("_mask.png") for _, m in pairs)
    train = {root / p for p in splits["train_pool"]["cut"]}
    assert not expected & train


def test_set_pairs_sorted_and_limited(tmp_path):
    for sub in ("images", "masks"):
        (tmp_path / "glue" / sub).mkdir(parents=True)
    for i in (2, 0, 1):
        for sub in ("images", "masks"):
            (tmp_path / "glue" / sub / f"s_{i}.png").write_bytes(b"")
    pairs = set_pairs(tmp_path, "glue", 2)
    assert [p.name for p, _ in pairs] == ["s_0.png", "s_1.png"]
    assert pairs[0][1] == tmp_path / "glue" / "masks" / "s_0.png"


def test_sample_grid_size():
    crops = [np.zeros((30, 30, 3), np.uint8)] * 40
    grid = sample_grid(crops, 6, seed=0)
    assert grid.shape == (6 * 164 + 4, 6 * 164 + 4, 3)
    assert sample_grid(crops[:5], 6, seed=0).shape[0] == 164 + 4
