"""Generation loop with a fake inpainter (no torch): output layout, filter, determinism, leakage."""

import json
from pathlib import Path

import numpy as np
import pytest

from defectgen.data.download import category_root
from defectgen.data.masks import MaskParams
from defectgen.data.refine import RefineParams
from defectgen.data.splits import build_splits, mask_path_for
from defectgen.detect.train_eval import load_extra_set
from defectgen.gen import generate as g

MASKS = MaskParams(0.7, (0, 360), (0.7, 1.3), (6, 12), 0.35, 2.5, 2)
REFINE = RefineParams(0.08, 1, 0.15, 0.02, 1, 1, 3, 3, 0.25)


def _settings(**kw) -> g.GenSettings:
    base = dict(
        defect="glue",
        k="3",
        n_accept=6,
        max_attempts=20,
        batch_size=4,
        seed=0,
        resolution=32,
        crop_px_range=(40, 56),
        mask_dilate_px=1,
        save_rejected=3,
    )
    return g.GenSettings(**{**base, **kw})


def paint(crops, masks, seeds):
    out = []
    for c, m in zip(crops, masks, strict=True):
        o = c.copy()
        o[m] = (20, 20, 20)
        out.append(o)
    return out


def noop(crops, masks, seeds):
    return [c.copy() for c in crops]


def shift(crops, masks, seeds):
    return [np.clip(c.astype(int) + 60, 0, 255).astype(np.uint8) for c in crops]


@pytest.fixture
def setup(fake_mvtec, data_cfg):
    root = category_root(data_cfg, fake_mvtec)
    return root, build_splits(root, data_cfg)


def _run(setup, tmp_path, inpaint, reader=None, **kw):
    root, splits = setup
    out = tmp_path / "syn" / "k3" / "glue"
    summary = g.generate_unit(
        _settings(**kw),
        splits,
        root,
        out,
        inpaint,
        MASKS,
        REFINE,
        reader=reader,
        log=lambda s: None,
    )
    return out, summary


def test_good_inpaint_fills_target_with_labels(setup, tmp_path):
    out, s = _run(setup, tmp_path, paint)
    assert s["complete"] and s["accepted"] == 6 and s["attempted"] >= 6
    names = sorted(p.name for p in (out / "images").glob("*.png"))
    assert names == [f"syn_glue_{i:04d}.png" for i in range(6)]
    assert sorted(p.name for p in (out / "masks").glob("*.png")) == names
    lines = (out / "samples.jsonl").read_text().splitlines()
    assert len(lines) == s["attempted"]
    assert json.loads((out / "done.json").read_text())["accepted"] == 6
    assert not out.with_name(".glue.tmp").exists()
    # readable by the detector, as a nested set
    assert len(load_extra_set(out.parent, ["glue"], 6)) == 6


def test_label_matches_painted_pixels(setup, tmp_path):
    import cv2

    out, _ = _run(setup, tmp_path, paint)
    image = cv2.imread(str(out / "images" / "syn_glue_0000.png"))
    label = cv2.imread(str(out / "masks" / "syn_glue_0000.png"), cv2.IMREAD_GRAYSCALE) > 0
    assert label.any()
    assert image[label].mean() < 70  # labelled pixels are the dark painted ones


def test_filter_rejects_no_change_and_background_leak(setup, tmp_path):
    out, s = _run(setup, tmp_path / "a", noop)
    assert s["accepted"] == 0 and s["attempted"] == 20 and not s["complete"]
    assert s["reasons"] == {"too_little_change": 20}
    assert len(list((out / "rejected").glob("*.png"))) == 3
    _, s2 = _run(setup, tmp_path / "b", shift)
    assert s2["reasons"].get("leak_outside_mask", 0) == 20


def test_generation_is_deterministic_and_batch_independent(setup, tmp_path):
    a, _ = _run(setup, tmp_path / "a", paint, batch_size=4)
    b, _ = _run(setup, tmp_path / "b", paint, batch_size=3)
    for name in ("syn_glue_0000.png", "syn_glue_0005.png"):
        assert (a / "images" / name).read_bytes() == (b / "images" / name).read_bytes()


def test_never_reads_val_test_or_real_defect_images(setup, tmp_path):
    root, splits = setup
    cleans = {root / p for p in splits["train_good"]}
    k_masks = {root / mask_path_for(img) for img in splits["k_subsets"]["3"]["glue"]}
    reader = g.GuardedReader(cleans | k_masks)
    _run(setup, tmp_path, paint, reader=reader)
    opened = {p.resolve() for p in reader.opened}
    assert opened <= {p.resolve() for p in cleans | k_masks}
    forbidden = {
        (root / rel).resolve()
        for split in ("val", "test")
        for imgs in splits[split].values()
        for img in imgs
        for rel in (img, *([mask_path_for(img)] if not img.startswith("test/good") else []))
    }
    forbidden |= {(root / img).resolve() for img in splits["k_subsets"]["3"]["glue"]}
    assert not opened & forbidden


def test_guarded_reader_refuses_eval_images(setup):
    root, splits = setup
    reader = g.GuardedReader({root / p for p in splits["train_good"]})
    with pytest.raises(g.GenerationLeakageError):
        reader(root / splits["test"]["glue"][0])


def test_attempt_seed_stable_and_distinct():
    assert g.attempt_seed(0, "3", "glue", 1) == g.attempt_seed(0, "3", "glue", 1)
    assert g.attempt_seed(0, "3", "glue", 1) != g.attempt_seed(0, "5", "glue", 1)


def test_manifest_and_lora_dir(tmp_path: Path):
    g.write_manifest(tmp_path / "k3", {"k": "3"})
    assert json.loads((tmp_path / "k3" / "manifest.json").read_text()) == {"k": "3"}
    with pytest.raises(FileNotFoundError):
        g.lora_dir_for(tmp_path, "3", "glue")
    final = tmp_path / "k3" / "glue" / "final"
    final.mkdir(parents=True)
    (final / "pytorch_lora_weights.safetensors").write_bytes(b"x")
    assert g.lora_dir_for(tmp_path, "3", "glue") == final
