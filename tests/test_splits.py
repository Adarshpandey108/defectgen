import copy
from pathlib import Path

import pytest

from defectgen.data.download import category_root
from defectgen.data.splits import (
    LeakageError,
    build_splits,
    k_subsets,
    k_train_images,
    load_splits,
    main,
    mask_path_for,
    save_splits,
    split_defect_type,
    split_good,
    validate_splits,
)
from tests.conftest import FAKE_COUNTS


@pytest.fixture
def splits(fake_mvtec: Path, data_cfg) -> dict:
    return build_splits(category_root(data_cfg, fake_mvtec), data_cfg)


def _all_images(split: dict) -> list[str]:
    return [img for images in split.values() for img in images]


def test_mask_path_for():
    assert mask_path_for("test/glue/003.png") == "ground_truth/glue/003_mask.png"


def test_split_sizes_follow_table(splits, data_cfg):
    for defect, n in FAKE_COUNTS.items():
        assert len(splits["test"][defect]) == 6
        assert len(splits["val"][defect]) == 3
        assert len(splits["train_pool"][defect]) == n - 9


def test_no_image_appears_in_two_splits(splits):
    groups = [
        _all_images(splits["test"]),
        _all_images(splits["val"]),
        _all_images(splits["train_pool"]),
        splits["train_good"],
    ]
    flat = [img for group in groups for img in group]
    assert len(flat) == len(set(flat))


def test_every_defect_image_is_assigned(splits, fake_mvtec, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    for defect in FAKE_COUNTS:
        on_disk = {p.relative_to(root).as_posix() for p in (root / "test" / defect).glob("*.png")}
        assigned = (
            set(splits["test"][defect])
            | set(splits["val"][defect])
            | set(splits["train_pool"][defect])
        )
        assert assigned == on_disk


def test_good_images_split_into_val_and_test_only(splits):
    assert splits["val"]["good"] and splits["test"]["good"]
    assert "good" not in splits["train_pool"]
    assert all(p.startswith("train/good/") for p in splits["train_good"])


def test_k_subsets_are_nested(splits):
    for defect in FAKE_COUNTS:
        k3 = set(splits["k_subsets"]["3"][defect])
        k5 = set(splits["k_subsets"]["5"][defect])
        kall = set(splits["k_subsets"]["all"][defect])
        assert len(k3) == 3 and len(k5) == 5
        assert k3 < k5 <= kall == set(splits["train_pool"][defect])


def test_splits_are_deterministic(fake_mvtec, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    assert build_splits(root, data_cfg) == build_splits(root, data_cfg)


def test_different_seed_changes_split(fake_mvtec, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    other = copy.deepcopy(data_cfg)
    other["splits"]["seed"] = 7
    assert build_splits(root, data_cfg)["test"] != build_splits(root, other)["test"]


def test_validate_catches_overlap(splits):
    bad = copy.deepcopy(splits)
    bad["val"]["glue"].append(bad["test"]["glue"][0])
    with pytest.raises(LeakageError):
        validate_splits(bad)


def test_validate_catches_k_subset_outside_pool(splits):
    bad = copy.deepcopy(splits)
    bad["k_subsets"]["3"]["cut"][0] = bad["test"]["cut"][0]
    with pytest.raises(LeakageError):
        validate_splits(bad)


def test_validate_catches_non_nested_k(splits):
    bad = copy.deepcopy(splits)
    bad["k_subsets"]["3"]["fold"][0] = bad["train_pool"]["fold"][-1]
    with pytest.raises(LeakageError):
        validate_splits(bad)


def test_split_defect_type_too_few_images():
    with pytest.raises(ValueError):
        split_defect_type(["a", "b"], 6, 3, 0, "x")


def test_split_good_fraction():
    test, val = split_good([f"g{i}" for i in range(30)], 0.33, 0)
    assert len(val) == 10 and len(test) == 20 and not set(test) & set(val)


def test_k_subsets_rejects_k_larger_than_pool():
    with pytest.raises(ValueError):
        k_subsets(["a", "b"], [3])


def test_k_train_images_lookup(splits):
    assert k_train_images(splits, 3) == splits["k_subsets"]["3"]
    with pytest.raises(KeyError):
        k_train_images(splits, 4)


def test_save_load_roundtrip(splits, tmp_path: Path):
    path = tmp_path / "splits.json"
    save_splits(splits, path)
    assert load_splits(path) == splits


def test_main_writes_file(fake_mvtec, tmp_path: Path):
    out = tmp_path / "s.json"
    assert main(["--data-root", str(fake_mvtec), "--out", str(out)]) == 0
    assert out.is_file()
    dry = tmp_path / "x.json"
    assert main(["--data-root", str(fake_mvtec), "--out", str(dry), "--dry-run"]) == 0
    assert not (tmp_path / "x.json").exists()
