"""Small image helpers for sample grids and mask overlays (numpy / OpenCV, BGR)."""

from __future__ import annotations

import cv2
import numpy as np


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Gray or bool -> 3-channel uint8 BGR."""
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw the mask outline on a copy of the image."""
    out = to_bgr(image).copy()
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def make_grid(images: list[np.ndarray], cols: int, tile: int, pad: int = 4) -> np.ndarray:
    """Tile images (any size, gray/BGR/bool) into a `cols`-wide grid of `tile`x`tile` cells."""
    if not images:
        raise ValueError("make_grid needs at least one image")
    if cols < 1 or tile < 1:
        raise ValueError("cols and tile must be positive")
    rows = -(-len(images) // cols)
    step = tile + pad
    grid = np.full((rows * step + pad, cols * step + pad, 3), 255, dtype=np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, cols)
        cell = cv2.resize(to_bgr(image), (tile, tile), interpolation=cv2.INTER_AREA)
        y, x = pad + r * step, pad + c * step
        grid[y : y + tile, x : x + tile] = cell
    return grid
