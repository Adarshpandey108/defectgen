"""Masks for synthetic defects (Phase 3), at native image scale.

Leakage rule: masks come ONLY from the K train-split masks of a defect type (randomly rotated,
scaled and moved) or from random blob shapes sized like those masks. Never from val or test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from defectgen.config import get

AUGMENTED, BLOB = "augmented_train", "random_blob"


@dataclass(frozen=True)
class MaskParams:
    augmented_share: float  # probability of an augmented train mask (else a random blob)
    rotate_deg: tuple[float, float]
    scale_range: tuple[float, float]
    blob_vertices: tuple[int, int]
    blob_roughness: float
    blob_max_aspect: float
    margin_px: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> MaskParams:
        mix = get(cfg, "masks.source_mix")
        total = float(mix[AUGMENTED]) + float(mix[BLOB])
        return cls(
            augmented_share=float(mix[AUGMENTED]) / total,
            rotate_deg=tuple(float(v) for v in get(cfg, "masks.rotate_deg")),
            scale_range=tuple(float(v) for v in get(cfg, "masks.scale_range")),
            blob_vertices=tuple(int(v) for v in get(cfg, "masks.blob_vertices")),
            blob_roughness=float(get(cfg, "masks.blob_roughness")),
            blob_max_aspect=float(get(cfg, "masks.blob_max_aspect")),
            margin_px=int(get(cfg, "masks.margin_px")),
        )


def trim(mask: np.ndarray) -> np.ndarray:
    """Crop a mask to the bounding box of its foreground."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Mask is empty")
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(bool)


def rotate_scale(patch: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    """Rotate + scale a binary patch on a canvas large enough to keep all of it, then trim."""
    h, w = patch.shape
    diag = int(np.ceil(np.hypot(h, w) * max(scale, 1.0))) + 4  # fits the patch before and after
    canvas = np.zeros((diag, diag), np.uint8)
    top, left = (diag - h) // 2, (diag - w) // 2
    canvas[top : top + h, left : left + w] = patch.astype(np.uint8) * 255
    m = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle_deg, scale)
    out = cv2.warpAffine(canvas, m, (diag, diag), flags=cv2.INTER_LINEAR) > 127
    return trim(out) if out.any() else trim(patch)


def equivalent_diameter(mask: np.ndarray) -> float:
    return float(np.sqrt(4 * mask.astype(bool).sum() / np.pi))


def random_blob(
    rng: np.random.Generator,
    diameter: float,
    vertices: tuple[int, int],
    roughness: float,
    max_aspect: float,
) -> np.ndarray:
    """Smooth random polygon with the area of a `diameter` disc, random elongation and angle."""
    n = int(rng.integers(vertices[0], vertices[1] + 1))
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    radii = 1 + roughness * rng.uniform(-1, 1, n)
    aspect = rng.uniform(1, max_aspect)
    pts = np.stack([np.cos(angles) * radii * aspect, np.sin(angles) * radii / aspect], axis=1)
    pts *= (diameter / 2) / np.sqrt(max(_polygon_area(pts), 1e-6) / np.pi)  # match target area
    size = int(np.ceil(np.abs(pts).max() * 2)) + 8
    canvas = np.zeros((size, size), np.uint8)
    cv2.fillPoly(canvas, [np.round(pts + size / 2).astype(np.int32)], 255)
    k = max(3, (int(diameter * 0.15) // 2) * 2 + 1)  # round off the polygon corners
    smooth = cv2.GaussianBlur(canvas, (k, k), 0) > 127
    if not smooth.any():
        smooth = canvas > 0
    return rotate_scale(trim(smooth), float(rng.uniform(0, 360)), 1.0)


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def place(patch: np.ndarray, size: int, rng: np.random.Generator, margin: int) -> np.ndarray:
    """Put `patch` at a random spot of a `size` x `size` canvas, `margin` px from the edges.

    Patches too big for the canvas are shrunk to fit (aspect kept).
    """
    room = size - 2 * margin
    if room <= 0:
        raise ValueError(f"margin {margin} too large for canvas {size}")
    h, w = patch.shape
    if h > room or w > room:
        f = room / max(h, w)
        new = (max(1, int(w * f)), max(1, int(h * f)))
        patch = cv2.resize(patch.astype(np.uint8), new, interpolation=cv2.INTER_NEAREST) > 0
        h, w = patch.shape
    top = margin + int(rng.integers(0, room - h + 1))
    left = margin + int(rng.integers(0, room - w + 1))
    out = np.zeros((size, size), bool)
    out[top : top + h, left : left + w] = patch
    return out


def sample_mask(
    train_masks: list[np.ndarray], size: int, rng: np.random.Generator, params: MaskParams
) -> tuple[np.ndarray, str, int]:
    """(mask of `size` x `size`, source kind, index of the train mask it was based on).

    Both kinds are anchored on a train mask: augmented copies its shape, blobs copy its size.
    """
    if not train_masks:
        raise ValueError("need at least one train mask")
    idx = int(rng.integers(0, len(train_masks)))
    src = trim(train_masks[idx])
    scale = float(rng.uniform(*params.scale_range))
    if rng.random() < params.augmented_share:
        kind = AUGMENTED
        patch = rotate_scale(src, float(rng.uniform(*params.rotate_deg)), scale)
    else:
        kind = BLOB
        patch = random_blob(
            rng,
            equivalent_diameter(src) * scale,
            params.blob_vertices,
            params.blob_roughness,
            params.blob_max_aspect,
        )
    return place(patch, size, rng, params.margin_px), kind, idx
