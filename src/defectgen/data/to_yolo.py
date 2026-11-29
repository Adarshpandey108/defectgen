"""Binary masks <-> YOLO segmentation polygon labels, and YOLO dataset folder writing.

YOLO seg label line: `<class_id> x1 y1 x2 y2 ...` with coordinates normalised to [0, 1].
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    """One image for a YOLO dataset. `mask`/`class_name` are None for clean images."""

    name: str  # unique file stem inside the dataset split
    image: Path
    mask: Path | None = None
    class_name: str | None = None


def read_mask(path: Path) -> np.ndarray:
    """Read a mask PNG as a boolean array (pixels > 127 are defect)."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return mask > 127


def mask_to_polygons(mask: np.ndarray, min_area_px: float) -> list[np.ndarray]:
    """Outer contours of each connected region, normalised to [0, 1], as (N, 2) arrays."""
    height, width = mask.shape[:2]
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in contours:
        if len(contour) < 3 or cv2.contourArea(contour) < min_area_px:
            continue
        points = contour.reshape(-1, 2).astype(np.float64)
        points[:, 0] /= width
        points[:, 1] /= height
        polygons.append(np.clip(points, 0.0, 1.0))
    return polygons


def polygons_to_mask(polygons: Iterable[np.ndarray], height: int, width: int) -> np.ndarray:
    """Rasterise normalised polygons back into a boolean mask."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    scale = np.array([width, height], dtype=np.float64)
    pts = [np.round(np.asarray(p) * scale).astype(np.int32) for p in polygons]
    if pts:
        cv2.fillPoly(canvas, pts, 1)
    return canvas.astype(bool)


def polygons_to_label_lines(polygons: Iterable[np.ndarray], class_id: int) -> list[str]:
    lines = []
    for poly in polygons:
        coords = " ".join(f"{v:.6f}" for v in np.asarray(poly).reshape(-1))
        lines.append(f"{class_id} {coords}")
    return lines


def label_lines_to_polygons(lines: Iterable[str]) -> list[tuple[int, np.ndarray]]:
    out = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        out.append((int(parts[0]), np.array(parts[1:], dtype=np.float64).reshape(-1, 2)))
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def _place_image(src: Path, dst: Path, link: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_sample(
    sample: Sample,
    out_dir: Path,
    split: str,
    class_ids: dict[str, int],
    min_area_px: float,
    link: bool,
) -> None:
    """Place one image under images/<split> and its label txt under labels/<split>."""
    img_dst = out_dir / "images" / split / f"{sample.name}{sample.image.suffix}"
    _place_image(sample.image, img_dst, link)
    lines: list[str] = []
    if sample.mask is not None:
        if sample.class_name not in class_ids:
            raise KeyError(f"Unknown class {sample.class_name!r} for {sample.image}")
        polygons = mask_to_polygons(read_mask(sample.mask), min_area_px)
        lines = polygons_to_label_lines(polygons, class_ids[sample.class_name])
    label_dst = out_dir / "labels" / split / f"{sample.name}.txt"
    label_dst.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_yolo_dataset(
    samples: dict[str, list[Sample]],
    class_names: list[str],
    out_dir: Path,
    min_area_px: float,
    link: bool = True,
) -> Path:
    """Write images/ + labels/ for train/val/test and a data.yaml. Returns the yaml path."""
    class_ids = {name: i for i, name in enumerate(class_names)}
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        names = [s.name for s in samples.get(split, [])]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate sample names in split {split}")
        for sample in samples.get(split, []):
            write_sample(sample, out_dir, split, class_ids, min_area_px, link)
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": dict(enumerate(class_names)),
            },
            sort_keys=False,
        )
    )
    return data_yaml
