"""Paste-back, label refinement and auto-reject for synthetic defects (Phase 3). Numpy/OpenCV only.

- composite: blend the inpainted crop into the clean image only inside the inpaint region, so
  every pixel outside it stays exactly the real clean image.
- refine_label: the label is the set of pixels that actually changed (inside the region), not
  the requested mask, so it matches what was painted. Faint defects change pixels in scattered
  specks, so gaps are closed with a kernel scaled to the region's size: one solid shape, like
  a real annotation.
- judge: reject samples where almost nothing changed inside the mask (counted on the raw changed
  pixels, so smoothing cannot rescue a weak sample), or where the model disturbed the background
  outside it (measured on the raw output, before compositing).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from defectgen.config import get
from defectgen.data.masks import equivalent_diameter

ACCEPTED = "accepted"
TOO_LITTLE_CHANGE = "too_little_change"
LEAK = "leak_outside_mask"
EMPTY_LABEL = "empty_label"


@dataclass(frozen=True)
class RefineParams:
    diff_threshold: float  # per-pixel change (0-1) that counts as painted
    blur_px: int  # light blur before differencing: ignore single-pixel noise
    min_changed_fraction: float
    max_leak_fraction: float
    leak_margin_px: int  # ring around the inpaint region ignored by the leak check
    leak_blur_px: int  # stronger blur for the leak check: catches colour / brightness shifts
    min_label_area_px: int
    feather_px: int
    close_frac: float  # label gap-closing kernel, as a share of the region's equivalent diameter

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RefineParams:
        r = get(cfg, "refine")
        return cls(
            diff_threshold=float(r["diff_threshold"]),
            blur_px=int(r["blur_px"]),
            min_changed_fraction=float(r["min_changed_fraction"]),
            max_leak_fraction=float(r["max_leak_fraction"]),
            leak_margin_px=int(r["leak_margin_px"]),
            leak_blur_px=int(r["leak_blur_px"]),
            min_label_area_px=int(r["min_label_area_px"]),
            feather_px=int(r["feather_px"]),
            close_frac=float(r["close_frac"]),
        )


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str
    changed_fraction: float
    leak_fraction: float
    label_area_px: int


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def _blur(image: np.ndarray, px: int) -> np.ndarray:
    img = image.astype(np.float32)
    return cv2.GaussianBlur(img, (_odd(px), _odd(px)), 0) if px > 1 else img


def change_map(clean: np.ndarray, other: np.ndarray, blur_px: int) -> np.ndarray:
    """Per-pixel change in [0, 1]: max over colour channels of |blur(a) - blur(b)| / 255."""
    if clean.shape != other.shape:
        raise ValueError(f"shape mismatch {clean.shape} vs {other.shape}")
    diff = np.abs(_blur(clean, blur_px) - _blur(other, blur_px)) / 255.0
    return diff.max(axis=2) if diff.ndim == 3 else diff


def composite(
    clean: np.ndarray, painted: np.ndarray, region: np.ndarray, feather_px: int
) -> np.ndarray:
    """Clean image with `painted` blended in. Soft edge inside `region`, zero effect outside."""
    alpha = region.astype(np.float32)
    if feather_px > 1:
        soft = cv2.GaussianBlur(alpha, (_odd(feather_px), _odd(feather_px)), 0)
        alpha = np.clip(2 * soft - 1, 0, 1) * alpha  # 0 at the region edge -> 1 inside it
    alpha = alpha[..., None]
    out = alpha * painted.astype(np.float32) + (1 - alpha) * clean.astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def keep_large(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area_px]
    return np.isin(labels, keep)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out > 0


def changed_pixels(
    clean: np.ndarray, result: np.ndarray, region: np.ndarray, params: RefineParams
) -> np.ndarray:
    """Raw per-pixel decision: changed by more than the threshold, inside `region`."""
    return (change_map(clean, result, params.blur_px) > params.diff_threshold) & region


def close_kernel(region: np.ndarray, close_frac: float) -> int:
    """Odd kernel size (>= 5) for closing label gaps, scaled to the region's size."""
    k = int(equivalent_diameter(region) * close_frac)
    return max(5, _odd(k))


def refine_label(
    clean: np.ndarray, result: np.ndarray, region: np.ndarray, params: RefineParams
) -> np.ndarray:
    """Pixels inside `region` that changed, merged into solid shapes and cleaned up."""
    changed = changed_pixels(clean, result, region, params)
    k = close_kernel(region, params.close_frac)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    return fill_holes(keep_large(closed & region, params.min_label_area_px)) & region


def leak_fraction(
    clean: np.ndarray, raw: np.ndarray, region: np.ndarray, params: RefineParams
) -> float:
    """Share of pixels outside the (grown) inpaint region that the model visibly changed."""
    grown = region
    if params.leak_margin_px > 0:
        k = 2 * params.leak_margin_px + 1
        grown = cv2.dilate(region.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    outside = ~grown
    if not outside.any():
        return 0.0
    changed = change_map(clean, raw, params.leak_blur_px) > params.diff_threshold
    return float((changed & outside).sum() / outside.sum())


def judge(
    label: np.ndarray, changed: np.ndarray, mask: np.ndarray, leak: float, params: RefineParams
) -> Decision:
    """Accept/reject one sample.

    `label` = refined label, `changed` = raw changed pixels, `mask` = requested defect mask
    (not dilated). The change share uses the raw pixels, never the smoothed label.
    """
    area = int(label.sum())
    changed = float((changed & mask).sum() / max(int(mask.sum()), 1))
    if leak > params.max_leak_fraction:
        reason = LEAK
    elif changed < params.min_changed_fraction:
        reason = TOO_LITTLE_CHANGE
    elif area < params.min_label_area_px:
        reason = EMPTY_LABEL
    else:
        reason = ACCEPTED
    return Decision(reason == ACCEPTED, reason, round(changed, 4), round(leak, 5), area)
