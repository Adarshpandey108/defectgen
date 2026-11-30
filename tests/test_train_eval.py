"""Leakage-guard and dataset-assembly tests for detect/train_eval.py (no GPU / ultralytics)."""

import json
from pathlib import Path

import pytest

from defectgen.data.download import category_root
from defectgen.data.splits import build_splits, mask_path_for
from defectgen.data.to_yolo import Sample
from defectgen.detect import train_eval as te
from tests.conftest import FAKE_COUNTS


@pytest.fixture
def setup(fake_mvtec: Path, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    return root, build_splits(root, data_cfg)


def test_run_id_is_stable():
    assert te.run_id_for("leather", "real", "3", 0, 0, 1) == "leather-real-k3-cp0-syn0-s1"


@pytest.mark.parametrize("k,n", [("3", 3), ("5", 5)])
def test_real_train_uses_only_k_images(setup, k, n):
    root, splits = setup
    samples = te.build_run_samples(splits, root, k, extra_train=[])
    assert len(samples["train"]) == n * len(FAKE_COUNTS)
    allowed = {root / img for imgs in splits["k_subsets"][k].values() for img in imgs}
    assert {s.image for s in samples["train"]} == allowed


def test_val_and_test_are_real_and_include_clean(setup):
    root, splits = setup
    samples = te.build_run_samples(splits, root, "3", extra_train=[])
    for split in ("val", "test"):
        assert all(s.image.is_relative_to(root) for s in samples[split])
        assert any(s.mask is None for s in samples[split])
    n_test_defects = sum(1 for s in samples["test"] if s.mask is not None)
    assert n_test_defects == 6 * len(FAKE_COUNTS)


def test_masks_point_to_ground_truth(setup):
    root, splits = setup
    img = splits["test"]["glue"][0]
    sample = te.real_sample(root, img, "glue")
    assert sample.mask == root / mask_path_for(img) and sample.mask.is_file()


def test_test_image_in_train_raises(setup):
    root, splits = setup
    leaked = te.real_sample(root, splits["test"]["cut"][0], "cut")
    with pytest.raises(te.LeakageError):
        te.build_run_samples(splits, root, "3", extra_train=[leaked])


def test_copy_paste_uses_only_k_sources(setup, detector_cfg, tmp_path: Path, monkeypatch):
    root, splits = setup
    seen: dict = {}

    def spy(sources, clean, per_type, out_dir, seed, params):
        seen.update(sources=sources, clean=clean)
        return {}

    monkeypatch.setattr(te, "generate_copy_paste", spy)
    te.ensure_copy_paste(splits, root, "3", 0, 2, detector_cfg, tmp_path / "cp")
    used = {p for pairs in seen["sources"].values() for p, _ in pairs}
    assert used == {root / i for imgs in splits["k_subsets"]["3"].values() for i in imgs}
    assert all("train/good" in c.as_posix() for c in seen["clean"])


def test_copy_paste_end_to_end(setup, detector_cfg, tmp_path: Path):
    root, splits = setup
    out = te.ensure_copy_paste(splits, root, "3", 0, 2, detector_cfg, tmp_path / "cp")
    extra = te.load_extra_set(out, list(FAKE_COUNTS), 2)
    samples = te.build_run_samples(splits, root, "3", extra)
    assert len(samples["train"]) == (3 + 2) * len(FAKE_COUNTS)


def test_load_extra_set_nested_and_too_few(tmp_path: Path):
    for i in range(4):
        for sub in ("images", "masks"):
            (tmp_path / "glue" / sub).mkdir(parents=True, exist_ok=True)
            (tmp_path / "glue" / sub / f"{i}.png").write_bytes(b"")
    two = te.load_extra_set(tmp_path, ["glue"], 2)
    three = te.load_extra_set(tmp_path, ["glue"], 3)
    assert {s.image for s in two} < {s.image for s in three}
    with pytest.raises(ValueError):
        te.load_extra_set(tmp_path, ["glue"], 5)


def test_synthetic_manifest_must_match_k(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(json.dumps({"k": "all"}))
    with pytest.raises(te.LeakageError):
        te.check_synthetic_manifest(tmp_path, "3")
    te.check_synthetic_manifest(tmp_path, "all")


def test_limit_for_dry_run():
    s = {"train": [Sample(str(i), Path(f"{i}.png")) for i in range(10)], "val": [], "test": []}
    assert len(te.limit(s, 4)["train"]) == 4


def test_validate_args():
    ok = te.parse_args(["--method", "real", "--k", "3", "--seed", "0"])
    te.validate_args(ok)
    with pytest.raises(SystemExit):
        te.validate_args(te.parse_args(["--method", "synthetic", "--k", "3", "--seed", "0"]))
    with pytest.raises(SystemExit):
        te.validate_args(
            te.parse_args(["--method", "real", "--k", "3", "--seed", "0", "--n-synthetic", "5"])
        )


def _fake_train(n: int) -> list[Sample]:
    return [Sample(f"img{i}", Path(f"/x/{i}.png"), Path(f"/x/{i}_m.png"), "cut") for i in range(n)]


@pytest.mark.parametrize("n,epoch", [(15, 1600), (47, 1600), (515, 1600), (1600, 1600), (3, 8)])
def test_resample_gives_equal_budget(n, epoch):
    out = te.resample_to_epoch(_fake_train(n), epoch, seed=0)
    assert len(out) == epoch
    assert len({s.name for s in out}) == epoch  # every entry is its own dataset file
    assert {s.image for s in out} == {s.image for s in _fake_train(n)}  # nothing dropped
    counts = [sum(s.image == t.image for s in out) for t in _fake_train(n)]
    assert max(counts) - min(counts) <= 1  # balanced: no image favoured


def test_resample_is_seeded():
    a = [s.name for s in te.resample_to_epoch(_fake_train(15), 100, seed=1)]
    b = [s.name for s in te.resample_to_epoch(_fake_train(15), 100, seed=1)]
    c = [s.name for s in te.resample_to_epoch(_fake_train(15), 100, seed=2)]
    assert a == b and a != c


def test_resample_refuses_set_larger_than_epoch():
    with pytest.raises(ValueError, match="epoch_images"):
        te.resample_to_epoch(_fake_train(10), 8, seed=0)


def test_epochs_run_reads_trainer():
    class Stopper:
        best_epoch = 7

    class Trainer:
        epoch = 16  # 0-based index of the last epoch
        stopper = Stopper()

    assert te.epochs_run(Trainer()) == (17, 7)
    assert te.epochs_run(object()) == ("", "")


def test_config_epoch_fits_largest_planned_train_set():
    from defectgen.config import load_config

    cfg = load_config("detector")
    largest = 47 + 5 * cfg["copy_paste"]["per_type"] + 5 * 200  # K=all + copy-paste + 200 syn
    assert cfg["model"]["epoch_images"] >= largest
