"""Copy-paste augmentation baseline (non-GenAI).

Cut real TRAIN defects out with their masks and paste them onto clean train/good images.
Answers the interview question: "why not just copy-paste?"

Output layout (shared with GenAI synthetic sets so the detector loads both the same way):
    <out_dir>/<defect_type>/images/<name>.png
    <out_dir>/<defect_type>/masks/<name>.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get
from defectgen.data.to_yolo import read_mask


@dataclass(frozen=True)
class CopyPasteParams:
    scale_range: tuple[float, float]
    margin_px: int
    feather_px: int
    max_tries: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> CopyPasteParams:
        lo, hi = get(cfg, "copy_paste.scale_range")
        return cls(
            scale_range=(float(lo), float(hi)),
            margin_px=int(get(cfg, "copy_paste.margin_px")),
            feather_px=int(get(cfg, "copy_paste.feather_px")) | 1,  # gaussian kernel must be odd
            max_tries=int(get(cfg, "copy_paste.max_tries")),
        )


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def extract_patch(
    image: np.ndarray, mask: np.ndarray, margin_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """Crop the defect's bounding box (+margin). Returns (patch image, patch bool mask)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Mask is empty; nothing to cut out")
    h, w = mask.shape
    y0, y1 = max(ys.min() - margin_px, 0), min(ys.max() + margin_px + 1, h)
    x0, x1 = max(xs.min() - margin_px, 0), min(xs.max() + margin_px + 1, w)
    return image[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()


def augment_patch(
    patch: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    scale_range: tuple[float, float],
    max_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Random 90-degree rotation, flips and scale (capped so the patch fits the target)."""
    k = int(rng.integers(0, 4))
    patch, mask = np.rot90(patch, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        patch, mask = patch[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        patch, mask = patch[::-1], mask[::-1]
    scale = float(rng.uniform(*scale_range))
    scale = min(scale, max_hw[0] / patch.shape[0], max_hw[1] / patch.shape[1])
    new_hw = (max(1, round(patch.shape[1] * scale)), max(1, round(patch.shape[0] * scale)))
    patch = cv2.resize(np.ascontiguousarray(patch), new_hw, interpolation=cv2.INTER_LINEAR)
    mask_u8 = np.ascontiguousarray(mask).astype(np.uint8)
    mask = cv2.resize(mask_u8, new_hw, interpolation=cv2.INTER_NEAREST).astype(bool)
    return patch, mask


def paste_patch(
    clean: np.ndarray, patch: np.ndarray, mask: np.ndarray, top: int, left: int, feather_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-blend the patch (soft edges) at (top, left). Returns (image, full-size bool mask)."""
    ph, pw = mask.shape
    alpha = mask.astype(np.float32)
    if feather_px > 1:
        alpha = cv2.GaussianBlur(alpha, (feather_px, feather_px), 0)
    alpha = alpha[..., None]
    out = clean.copy()
    region = out[top : top + ph, left : left + pw].astype(np.float32)
    blended = alpha * patch.astype(np.float32) + (1.0 - alpha) * region
    out[top : top + ph, left : left + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    full_mask = np.zeros(clean.shape[:2], dtype=bool)
    full_mask[top : top + ph, left : left + pw] = mask
    return out, full_mask


def make_one(
    defect_image: np.ndarray,
    defect_mask: np.ndarray,
    clean: np.ndarray,
    rng: np.random.Generator,
    params: CopyPasteParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut one defect, augment it, paste it at a random location on `clean`."""
    patch, pmask = extract_patch(defect_image, defect_mask, params.margin_px)
    patch, pmask = augment_patch(patch, pmask, rng, params.scale_range, clean.shape[:2])
    top = int(rng.integers(0, clean.shape[0] - pmask.shape[0] + 1))
    left = int(rng.integers(0, clean.shape[1] - pmask.shape[1] + 1))
    return paste_patch(clean, patch, pmask, top, left, params.feather_px)


def generate_copy_paste(
    sources: dict[str, list[tuple[Path, Path]]],
    clean_images: list[Path],
    per_type: int,
    out_dir: Path,
    seed: int,
    params: CopyPasteParams,
) -> dict[str, int]:
    """Write `per_type` copy-paste images per defect type. Returns count written per type.

    `sources` maps defect type -> [(image, mask)] and MUST come from the K train subset only.
    """
    rng = np.random.default_rng(seed)
    written: dict[str, int] = {}
    for defect, pairs in sources.items():
        if not pairs:
            raise ValueError(f"No source defects for {defect}")
        img_dir, mask_dir = out_dir / defect / "images", out_dir / defect / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        loaded = [(read_image(i), read_mask(m)) for i, m in pairs]
        for idx in range(per_type):
            defect_img, defect_mask = loaded[int(rng.integers(len(loaded)))]
            clean = read_image(clean_images[int(rng.integers(len(clean_images)))])
            for _ in range(params.max_tries):
                image, mask = make_one(defect_img, defect_mask, clean, rng, params)
                if mask.any():
                    break
            name = f"cp_{defect}_{idx:04d}.png"
            cv2.imwrite(str(img_dir / name), image)
            cv2.imwrite(str(mask_dir / name), mask.astype(np.uint8) * 255)
        written[defect] = per_type
    return written
