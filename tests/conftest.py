"""Fixtures: a tiny fake MVTec AD category with the real folder layout and leather counts."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from defectgen.config import load_config

SIZE = 64
FAKE_COUNTS = {"color": 19, "cut": 19, "fold": 17, "glue": 19, "poke": 18}
N_TRAIN_GOOD = 12
N_TEST_GOOD = 9


def _texture(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(90, 140, size=(SIZE, SIZE, 3), dtype=np.uint8)


def _write_defect(root: Path, defect: str, idx: int, rng: np.random.Generator) -> None:
    image = _texture(rng)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cx, cy = rng.integers(16, 48, size=2)
    axes = tuple(int(a) for a in rng.integers(4, 12, size=2))
    cv2.ellipse(mask, (int(cx), int(cy)), axes, int(rng.integers(0, 180)), 0, 360, 255, -1)
    image[mask > 0] = (30, 30, 200)
    cv2.imwrite(str(root / "test" / defect / f"{idx:03d}.png"), image)
    cv2.imwrite(str(root / "ground_truth" / defect / f"{idx:03d}_mask.png"), mask)


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    """Returns the data_root; the category lives at <data_root>/mvtec_ad/leather."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data" / "mvtec_ad" / "leather"
    for sub in ["train/good", "test/good", *[f"test/{d}" for d in FAKE_COUNTS]]:
        (root / sub).mkdir(parents=True)
    for defect in FAKE_COUNTS:
        (root / "ground_truth" / defect).mkdir(parents=True)
    for i in range(N_TRAIN_GOOD):
        cv2.imwrite(str(root / "train" / "good" / f"{i:03d}.png"), _texture(rng))
    for i in range(N_TEST_GOOD):
        cv2.imwrite(str(root / "test" / "good" / f"{i:03d}.png"), _texture(rng))
    for defect, n in FAKE_COUNTS.items():
        for i in range(n):
            _write_defect(root, defect, i, rng)
    return tmp_path / "data"


@pytest.fixture
def data_cfg() -> dict:
    return load_config("data")


@pytest.fixture
def detector_cfg() -> dict:
    return load_config("detector")
