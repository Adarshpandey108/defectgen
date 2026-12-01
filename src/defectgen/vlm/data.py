"""Image/caption lists for the VLM (Phase 7). Same leakage rules as the detector:

- val and test are real images only (defects + clean), from the fixed splits;
- training uses the K real train defects, real train/good images, and (method "synthetic")
  the GenAI images generated for the same K;
- caption size cuts come from the K train masks only.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get
from defectgen.data.splits import LeakageError, Splits, k_train_images, mask_path_for
from defectgen.vlm.captions import CaptionParams, describe, size_cuts


@dataclass(frozen=True)
class Item:
    image: Path
    caption: str
    source: str  # real | synthetic | clean


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 0


def caption_params(splits: Splits, cat_root: Path, k: str, cfg: dict[str, Any]) -> CaptionParams:
    """Caption rules for regime K; size cuts from the K train masks only."""
    masks = [
        read_mask(cat_root / mask_path_for(img))
        for imgs in k_train_images(splits, k).values()
        for img in imgs
    ]
    quantiles = tuple(float(q) for q in get(cfg, "captions.size_cuts"))
    return CaptionParams.from_config(cfg, size_cuts(masks, quantiles))


def real_items(
    images: list[str], defect: str | None, cat_root: Path, p: CaptionParams
) -> list[Item]:
    out = []
    for rel in images:
        mask = read_mask(cat_root / mask_path_for(rel)) if defect else None
        out.append(Item(cat_root / rel, describe(defect, mask, p), "real" if defect else "clean"))
    return out


def eval_items(splits: Splits, split: str, cat_root: Path, p: CaptionParams) -> list[Item]:
    """Real val or test images: every defect type + the clean ones."""
    if split not in ("val", "test"):
        raise ValueError(split)
    items = []
    for defect, imgs in sorted(splits[split].items()):
        items += real_items(sorted(imgs), None if defect == "good" else defect, cat_root, p)
    return items


def synthetic_items(
    set_dir: Path, k: str, defects: list[str], n: int, p: CaptionParams
) -> list[Item]:
    """First n GenAI images per type (same order as the detector used), captioned from labels."""
    manifest = set_dir / "manifest.json"
    if manifest.is_file() and str(json.loads(manifest.read_text())["k"]) != str(k):
        raise LeakageError(f"{set_dir} was generated for another K, not {k}")
    items = []
    for d in defects:
        images = sorted((set_dir / d / "images").glob("*.png"))[:n]
        if len(images) < n:
            raise FileNotFoundError(f"{set_dir / d}: {len(images)} < {n} images")
        for img in images:
            items.append(
                Item(img, describe(d, read_mask(set_dir / d / "masks" / img.name), p), "synthetic")
            )
    return items


def train_items(
    splits: Splits,
    cat_root: Path,
    k: str,
    method: str,
    cfg: dict[str, Any],
    p: CaptionParams,
    synthetic_dir: Path | None,
) -> list[Item]:
    items = []
    for defect, imgs in sorted(k_train_images(splits, k).items()):
        items += real_items(sorted(imgs), defect, cat_root, p)
    n_clean = int(get(cfg, "n_clean_train"))
    clean = random.Random(f"clean:{k}").sample(sorted(splits["train_good"]), n_clean)
    items += real_items(sorted(clean), None, cat_root, p)
    if method == "synthetic":
        if synthetic_dir is None:
            raise ValueError("method 'synthetic' needs the GenAI set for this K")
        defects = sorted(k_train_images(splits, k))
        items += synthetic_items(synthetic_dir, k, defects, int(get(cfg, "n_synthetic")), p)
    elif method != "real":
        raise ValueError(f"unknown method {method!r}")
    check_no_leak(items, splits, cat_root)
    return items


def check_no_leak(train: list[Item], splits: Splits, cat_root: Path) -> None:
    held_out = {
        (cat_root / img).resolve()
        for split in ("val", "test")
        for imgs in splits[split].values()
        for img in imgs
    }
    leaked = [i.image for i in train if i.image.resolve() in held_out]
    if leaked:
        raise LeakageError(f"{len(leaked)} val/test images in VLM training data: {leaked[:3]}")


def epoch_order(items: list[Item], epoch_images: int, seed: int, epoch: int) -> list[Item]:
    """Exactly epoch_images items: whole shuffled copies, then a random remainder (same budget
    for every method, like the detector)."""
    if not items:
        raise ValueError("no training items")
    rng = random.Random(f"{seed}:{epoch}")
    out: list[Item] = []
    while len(out) + len(items) <= epoch_images:
        out += rng.sample(items, len(items))
    out += rng.sample(items, epoch_images - len(out))
    return out
