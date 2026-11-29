from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from defectgen.data.to_yolo import (
    Sample,
    label_lines_to_polygons,
    mask_iou,
    mask_to_polygons,
    polygons_to_label_lines,
    polygons_to_mask,
    read_mask,
    write_yolo_dataset,
)


def _ellipse_mask(h=256, w=320, center=(150, 120), axes=(60, 30), angle=25) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
    return mask.astype(bool)


def _blob_mask(seed: int, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 12)
    return noise > np.quantile(noise, 0.85)


@pytest.mark.parametrize(
    "mask",
    [
        _ellipse_mask(),
        _ellipse_mask(axes=(10, 4)),
        _blob_mask(0),
        _blob_mask(1),
        _blob_mask(2),
    ],
)
def test_polygon_label_roundtrip_iou_above_095(mask):
    h, w = mask.shape
    lines = polygons_to_label_lines(mask_to_polygons(mask, min_area_px=0), class_id=2)
    parsed = label_lines_to_polygons(lines)
    assert all(cls == 2 for cls, _ in parsed)
    restored = polygons_to_mask([p for _, p in parsed], h, w)
    assert mask_iou(mask, restored) > 0.95


def test_polygons_are_normalised():
    for poly in mask_to_polygons(_ellipse_mask(), min_area_px=0):
        assert poly.min() >= 0.0 and poly.max() <= 1.0


def test_multiple_regions_and_min_area():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    mask[60:90, 50:95] = True
    mask[5, 90] = True  # 1-pixel speck
    assert len(mask_to_polygons(mask, min_area_px=10)) == 2


def test_empty_mask_gives_no_polygons():
    assert mask_to_polygons(np.zeros((10, 10), dtype=bool), 0) == []
    assert not polygons_to_mask([], 10, 10).any()


def test_mask_iou_edge_cases():
    empty = np.zeros((4, 4), dtype=bool)
    assert mask_iou(empty, empty) == 1.0
    full = ~empty
    assert mask_iou(full, empty) == 0.0


def test_read_mask(tmp_path: Path):
    path = tmp_path / "m.png"
    arr = np.zeros((8, 8), dtype=np.uint8)
    arr[2:4, 2:4] = 255
    cv2.imwrite(str(path), arr)
    assert read_mask(path).sum() == 4
    with pytest.raises(FileNotFoundError):
        read_mask(tmp_path / "missing.png")


def _write_pair(tmp_path: Path, name: str) -> tuple[Path, Path]:
    img = tmp_path / f"{name}.png"
    mask = tmp_path / f"{name}_mask.png"
    cv2.imwrite(str(img), np.full((64, 64, 3), 120, dtype=np.uint8))
    m = np.zeros((64, 64), dtype=np.uint8)
    m[10:30, 20:40] = 255
    cv2.imwrite(str(mask), m)
    return img, mask


@pytest.mark.parametrize("link", [True, False])
def test_write_yolo_dataset(tmp_path: Path, link: bool):
    img, mask = _write_pair(tmp_path, "d")
    clean, _ = _write_pair(tmp_path, "c")
    out = tmp_path / "ds"
    data_yaml = write_yolo_dataset(
        {
            "train": [Sample("glue_000", img, mask, "glue")],
            "val": [Sample("good_000", clean)],
            "test": [Sample("glue_001", img, mask, "glue")],
        },
        ["color", "glue"],
        out,
        min_area_px=10,
        link=link,
    )
    meta = yaml.safe_load(data_yaml.read_text())
    assert meta["names"] == {0: "color", 1: "glue"}
    assert (out / "images" / "train" / "glue_000.png").exists()
    assert (out / "labels" / "train" / "glue_000.txt").read_text().startswith("1 ")
    assert (out / "labels" / "val" / "good_000.txt").read_text() == ""


def test_write_yolo_dataset_rejects_unknown_class(tmp_path: Path):
    img, mask = _write_pair(tmp_path, "d")
    with pytest.raises(KeyError):
        write_yolo_dataset({"train": [Sample("x", img, mask, "zzz")]}, ["glue"], tmp_path / "o", 0)


def test_write_yolo_dataset_rejects_duplicate_names(tmp_path: Path):
    img, mask = _write_pair(tmp_path, "d")
    dup = [Sample("x", img, mask, "glue"), Sample("x", img, mask, "glue")]
    with pytest.raises(ValueError):
        write_yolo_dataset({"train": dup}, ["glue"], tmp_path / "o", 0)
