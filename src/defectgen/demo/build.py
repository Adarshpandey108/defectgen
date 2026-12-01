"""Build the Space's assets from local results (Phase 6). Nothing here trains or generates.

Writes into paths.assets_dir:
    models/real_only.pt, models/genai.pt   detectors for configs/demo.yaml K (best VAL seed each)
    examples/*.jpg                         a few real test images to click on
    gallery/*.jpg + gallery.json           clean | GenAI defect | label, per defect type and K
    results/                               report tables, plots and sample grids
    info.json                              which runs were picked, with their val and test scores

Usage:
    python -m defectgen.demo.build            # or: make demo-assets
    python -m defectgen.demo.build --dry-run  # print the plan, write nothing
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get, load_config
from defectgen.data.download import category_root
from defectgen.data.splits import load_splits
from defectgen.results import read_rows

VAL, TEST = "val_mask_map50", "test_mask_map50"


def best_val_run(rows: list[dict[str, str]], method: str, k: str, n_syn: int) -> dict[str, str]:
    """The seed with the highest val mask mAP50 for (method, K, amount); ties -> lowest seed."""
    runs = [
        r
        for r in rows
        if r["method"] == method and str(r["k"]) == k and int(r.get("n_synthetic") or 0) == n_syn
    ]
    if not runs:
        raise ValueError(f"no {method} runs for K={k}, n_synthetic={n_syn}")
    return max(runs, key=lambda r: (float(r[VAL]), -int(r["seed"])))


def find_weights(run_id: str, dirs: list[Path]) -> Path:
    for d in dirs:
        p = d / f"{run_id}.pt"
        if p.is_file():
            return p
    raise FileNotFoundError(f"{run_id}.pt not found in {[str(d) for d in dirs]}")


def crop_box(mask: np.ndarray, min_px: int, max_px: int, zoom: float) -> tuple[int, int, int]:
    """(top, left, side) of a square crop centred on the mask, sized to it, inside the image.

    side = zoom x the mask's larger bounding-box side, clamped to [min_px, max_px].
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    h, w = mask.shape
    extent = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    side = min(int(np.clip(extent * zoom, min_px, max_px)), h, w)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    top = int(np.clip(round(cy - side / 2), 0, h - side))
    left = int(np.clip(round(cx - side / 2), 0, w - side))
    return top, left, side


def triptych(
    clean: np.ndarray,
    generated: np.ndarray,
    label: np.ndarray,
    crop: tuple[int, int, float],
    tile_px: int,
) -> np.ndarray:
    """clean | generated | generated with the label outline, cropped around the defect.

    crop = (min side px, max side px, zoom), see crop_box.
    """
    top, left, side = crop_box(label, *crop)

    def cut(img: np.ndarray) -> np.ndarray:
        tile = img[top : top + side, left : left + side]
        return cv2.resize(tile, (tile_px, tile_px), interpolation=cv2.INTER_AREA)

    outlined = cut(generated).copy()
    small = cv2.resize(
        label[top : top + side, left : left + side].astype(np.uint8),
        (tile_px, tile_px),
        interpolation=cv2.INTER_NEAREST,
    )
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outlined, contours, -1, (0, 255, 0), 2)
    gap = np.full((tile_px, 6, 3), 255, np.uint8)
    return np.hstack([cut(clean), gap, cut(generated), gap, outlined])


def accepted_samples(unit_dir: Path, limit: int) -> list[dict[str, Any]]:
    """First `limit` accepted samples of a unit whose image + mask are present locally."""
    out = []
    for line in (unit_dir / "samples.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("accepted") and (unit_dir / "images" / rec["file"]).is_file():
            out.append(rec)
        if len(out) == limit:
            break
    return out


def build_gallery(
    syn_root: Path, cat_root: Path, defects: list[str], cfg: dict[str, Any], out: Path, dry: bool
) -> list[dict[str, str]]:
    entries = []
    for k in [str(k) for k in get(cfg, "gallery.k_values")]:
        for d in defects:
            unit = syn_root / f"k{k}" / d
            for rec in accepted_samples(unit, int(get(cfg, "gallery.per_unit"))):
                name = f"k{k}_{rec['file'].replace('.png', '.jpg')}"
                caption = f"{d} · trained on {'all' if k == 'all' else k} real {d} defects"
                entries.append({"file": f"gallery/{name}", "caption": caption, "defect": d, "k": k})
                if dry:
                    continue
                clean = cv2.imread(str(cat_root / rec["clean"]))
                gen = cv2.imread(str(unit / "images" / rec["file"]))
                label = cv2.imread(str(unit / "masks" / rec["file"]), cv2.IMREAD_GRAYSCALE) > 0
                crop = (
                    int(get(cfg, "gallery.crop_min_px")),
                    int(get(cfg, "gallery.crop_max_px")),
                    float(get(cfg, "gallery.crop_zoom")),
                )
                panel = triptych(clean, gen, label, crop, int(get(cfg, "gallery.tile_px")))
                (out / "gallery").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / entries[-1]["file"]), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return entries


def pick_examples(splits: Any, defects: list[str], per_defect: int) -> list[str]:
    """Real TEST images (never trained on) to click on in the Detect tab, plus one clean one."""
    picks = [img for d in defects for img in sorted(splits["test"][d])[:per_defect]]
    return picks + sorted(splits["test"]["good"])[:1]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="demo")
    p.add_argument("--data-config", default="data")
    p.add_argument("--detector-config", default="detector")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, data_cfg = load_config(args.config), load_config(args.data_config)
    det_cfg = load_config(args.detector_config)
    k = str(get(cfg, "k"))
    out = Path(get(cfg, "paths.assets_dir"))
    res = args.results_dir
    defects = list(get(data_cfg, "defect_types"))
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(Path(get(data_cfg, "paths.splits_file")))

    selection = json.loads((res / "selection.json").read_text())
    n_syn = int(selection["per_k"][k]["n_synthetic"])
    detector = read_rows(res / Path(get(det_cfg, "paths.detector_csv")).name)
    runs = {
        "real_only": best_val_run(detector, "real", k, 0),
        "genai": best_val_run(detector, "synthetic", k, n_syn),
    }
    weight_dirs = [Path(d) for d in get(cfg, "paths.weights_dirs")]
    info = {
        "k": k,
        "n_synthetic": n_syn,
        "models": {
            name: {"run_id": r["run_id"], "seed": r["seed"], VAL: r[VAL], TEST: r[TEST]}
            for name, r in runs.items()
        },
        "detect": {"conf": float(get(cfg, "detect.conf")), "imgsz": int(get(cfg, "detect.imgsz"))},
        "links": {
            "github": str(get(cfg, "hub.github_url")),
            "lora": f"https://huggingface.co/{get(cfg, 'hub.lora_repo_id')}",
        },
    }
    examples = pick_examples(splits, defects, int(get(cfg, "detect.examples_per_defect")))
    syn_root = Path(get(cfg, "paths.synthetic_dir"))
    gallery = build_gallery(syn_root, cat_root, defects, cfg, out, args.dry_run)
    print(json.dumps(info, indent=2))
    print(f"[demo] {len(examples)} examples, {len(gallery)} gallery panels -> {out}")
    if args.dry_run:
        return 0

    (out / "models").mkdir(parents=True, exist_ok=True)
    for name, r in runs.items():
        shutil.copy(find_weights(r["run_id"], weight_dirs), out / "models" / f"{name}.pt")
    (out / "examples").mkdir(parents=True, exist_ok=True)
    for rel in examples:
        img = cv2.imread(str(cat_root / rel))
        name = rel.replace("test/", "").replace("/", "_").replace(".png", ".jpg")
        cv2.imwrite(str(out / "examples" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "gallery.json").write_text(json.dumps(gallery, indent=1) + "\n")
    shutil.copytree(res / "plots", out / "results" / "plots", dirs_exist_ok=True)
    shutil.copytree(res / "grids", out / "results" / "grids", dirs_exist_ok=True)
    shutil.copy(res / "report.md", out / "results" / "report.md")
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[demo] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
