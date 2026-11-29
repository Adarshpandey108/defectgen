"""Training / sampling examples for the inpainting LoRA (numpy + OpenCV only, no torch).

Leakage rule: a LoRA for regime K may only see the K train-split defects of its type, and
sample grids paint onto clean `train/good` images only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get
from defectgen.data.splits import Splits, k_train_images, mask_path_for


class LoraLeakageError(AssertionError):
    """A non-train image was about to be used for LoRA training or sampling."""


@dataclass(frozen=True)
class AugmentParams:
    resolution: int
    crop_px_range: tuple[int, int]
    center_jitter: float
    hflip: bool
    vflip: bool
    rot90: bool
    mask_dilate_px: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> AugmentParams:
        lo, hi = get(cfg, "augment.crop_px_range")
        return cls(
            resolution=int(get(cfg, "resolution")),
            crop_px_range=(int(lo), int(hi)),
            center_jitter=float(get(cfg, "augment.center_jitter")),
            hflip=bool(get(cfg, "augment.hflip")),
            vflip=bool(get(cfg, "augment.vflip")),
            rot90=bool(get(cfg, "augment.rot90")),
            mask_dilate_px=int(get(cfg, "augment.mask_dilate_px")),
        )


def training_pairs(splits: Splits, cat_root: Path, defect: str, k: str) -> list[tuple[Path, Path]]:
    """(image, mask) paths of the K train defects of one type. Nothing else is allowed."""
    images = k_train_images(splits, k)[defect]
    pool = set(splits["train_pool"][defect])
    outside = [img for img in images if img not in pool]
    if outside:
        raise LoraLeakageError(f"K={k}/{defect} lists non-train images: {outside}")
    return [(cat_root / img, cat_root / mask_path_for(img)) for img in images]


def clean_images(splits: Splits, cat_root: Path) -> list[Path]:
    """Clean images the LoRA may paint onto in sample grids (train/good only)."""
    paths = splits["train_good"]
    if any(not p.startswith("train/good/") for p in paths):
        raise LoraLeakageError("train_good contains a path outside train/good")
    return [cat_root / p for p in paths]


def crop_window(
    shape: tuple[int, int],
    center: tuple[float, float],
    crop_px: int,
    jitter: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Top-left of a `crop_px` square that keeps `center` near the crop centre (+/- jitter)."""
    h, w = shape
    crop_px = min(crop_px, h, w)
    cy, cx = center
    dy, dx = rng.uniform(-jitter, jitter, size=2) * crop_px
    top = int(np.clip(round(cy - crop_px / 2 + dy), 0, h - crop_px))
    left = int(np.clip(round(cx - crop_px / 2 + dx), 0, w - crop_px))
    return top, left


def defect_center(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Mask is empty")
    return float(ys.mean()), float(xs.mean())


def flip_rotate(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, params: AugmentParams
) -> tuple[np.ndarray, np.ndarray]:
    if params.hflip and rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if params.vflip and rng.random() < 0.5:
        image, mask = image[::-1], mask[::-1]
    if params.rot90:
        k = int(rng.integers(0, 4))
        image, mask = np.rot90(image, k), np.rot90(mask, k)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def resize_pair(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    return img, msk


def make_training_example(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, params: AugmentParams
) -> tuple[np.ndarray, np.ndarray]:
    """Random native-scale crop around the defect -> flips/rot90 -> resize -> dilate mask."""
    crop_px = int(rng.integers(params.crop_px_range[0], params.crop_px_range[1] + 1))
    top, left = crop_window(mask.shape, defect_center(mask), crop_px, params.center_jitter, rng)
    side = min(crop_px, *mask.shape)
    img = image[top : top + side, left : left + side]
    msk = mask[top : top + side, left : left + side]
    img, msk = flip_rotate(img, msk, rng, params)
    img, msk = resize_pair(img, msk, params.resolution)
    msk = dilate(msk, params.mask_dilate_px)
    if not msk.any():  # defect fell outside the crop (very large jitter); retry centred
        return make_training_example(image, mask, rng, _no_jitter(params))
    return img, msk


def make_sampling_input(
    clean: np.ndarray,
    mask_source: np.ndarray,
    rng: np.random.Generator,
    params: AugmentParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean train/good crop + a train-defect mask (augmented) at the same native scale."""
    blank = np.zeros((*mask_source.shape, 3), np.uint8)  # only the augmented mask is needed
    _, mask = make_training_example(blank, mask_source, rng, params)
    lo, hi = params.crop_px_range
    crop_px = min(int(rng.integers(lo, hi + 1)), *clean.shape[:2])
    top = int(rng.integers(0, clean.shape[0] - crop_px + 1))
    left = int(rng.integers(0, clean.shape[1] - crop_px + 1))
    crop = clean[top : top + crop_px, left : left + crop_px]
    crop = cv2.resize(crop, (params.resolution, params.resolution), interpolation=cv2.INTER_AREA)
    return crop, mask


def _no_jitter(params: AugmentParams) -> AugmentParams:
    return AugmentParams(
        params.resolution,
        params.crop_px_range,
        0.0,
        params.hflip,
        params.vflip,
        params.rot90,
        params.mask_dilate_px,
    )


def prompt_for(cfg: dict[str, Any], defect: str) -> str:
    overrides = get(cfg, "prompts", default={}) or {}
    return overrides.get(defect) or str(get(cfg, "prompt_template")).format(defect=defect)
