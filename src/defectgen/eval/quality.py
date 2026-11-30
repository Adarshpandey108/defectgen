"""Phase 3 quality checks -> results/quality.csv, plus a 6 x 6 sample grid per type and K.

For every K and defect type, compares defect crops of
    real       held-out real defects (val + test; never seen by any LoRA)
against
    synthetic  accepted GenAI samples (Phase 3 output)
    copy_paste the non-GenAI baseline, built from the same K train defects
with KID and a real-vs-fake classifier. These numbers are REPORTED only: no setting is chosen
from them, so using test images here cannot leak into any decision.

Usage:
    python -m defectgen.eval.quality --synthetic-dir outputs/synthetic
    python -m defectgen.eval.quality --synthetic-dir outputs/synthetic --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from defectgen.config import get, load_config
from defectgen.data.download import category_root
from defectgen.data.splits import Splits, load_splits, mask_path_for
from defectgen.detect.train_eval import ensure_copy_paste
from defectgen.eval.kid import inception_features, kid
from defectgen.eval.realfake import realfake_accuracy
from defectgen.results import append_result, run_exists
from defectgen.viz import make_grid


def defect_crop(image: np.ndarray, mask: np.ndarray, crop_px: int) -> np.ndarray:
    """Square crop of side `crop_px` centred on the mask's centre of mass, kept inside the image."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    h, w = mask.shape[:2]
    side = min(crop_px, h, w)
    top = int(np.clip(round(ys.mean() - side / 2), 0, h - side))
    left = int(np.clip(round(xs.mean() - side / 2), 0, w - side))
    return image[top : top + side, left : left + side]


def held_out_real(splits: Splits, cat_root: Path, defect: str) -> list[tuple[Path, Path]]:
    """(image, mask) of the real val + test defects of one type."""
    return [
        (cat_root / img, cat_root / mask_path_for(img))
        for split in ("val", "test")
        for img in splits[split].get(defect, [])
    ]


def set_pairs(set_dir: Path, defect: str, limit: int | None = None) -> list[tuple[Path, Path]]:
    """(image, mask) of a synthetic / copy-paste set, sorted (first N = the N used in training)."""
    images = sorted((set_dir / defect / "images").glob("*.png"))[:limit]
    return [(p, set_dir / defect / "masks" / p.name) for p in images]


def load_crops(pairs: list[tuple[Path, Path]], crop_px: int) -> list[np.ndarray]:
    crops = []
    for img_path, mask_path in pairs:
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"{img_path} / {mask_path}")
        crops.append(defect_crop(image, mask > 0, crop_px))
    return crops


def sample_grid(crops: list[np.ndarray], size: int, seed: int) -> np.ndarray:
    """size x size grid of random crops (fewer if there are not enough)."""
    rng = np.random.default_rng(seed)
    n = min(size * size, len(crops))
    pick = rng.choice(len(crops), n, replace=False)
    return make_grid([crops[i] for i in sorted(pick)], cols=size, tile=160)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--synthetic-dir", type=Path, default=None, help="default: paths.output_dir")
    p.add_argument("--k", nargs="+", default=None, help="default: data.yaml k_values")
    p.add_argument("--work-dir", type=Path, default=None, help="where copy-paste sets are built")
    p.add_argument("--results-csv", type=Path, default=None, help="default: paths.quality_csv")
    p.add_argument("--grid-dir", type=Path, default=None, help="default: <synthetic-dir>/grids")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--config", default="generate")
    p.add_argument("--data-config", default="data")
    p.add_argument("--detector-config", default="detector")
    p.add_argument("--dry-run", action="store_true", help="K=3, 2 subsets/repeats, no CSV")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    cfg, data_cfg = load_config(args.config), load_config(args.data_config)
    det_cfg = load_config(args.detector_config)
    category, defects = get(data_cfg, "category"), list(get(data_cfg, "defect_types"))
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(args.splits or Path(get(data_cfg, "paths.splits_file")))
    syn_root = args.synthetic_dir or Path(get(cfg, "paths.output_dir"))
    work_dir = args.work_dir or Path(get(det_cfg, "paths.work_dir"))
    csv_path = args.results_csv or Path(get(cfg, "paths.quality_csv"))
    grid_dir = args.grid_dir or syn_root / "grids"
    crop_px, seed = int(get(cfg, "quality.crop_px")), int(get(cfg, "sampling.seed"))
    n_syn = int(get(cfg, "images_per_type"))
    n_cp = int(get(det_cfg, "copy_paste.per_type"))
    subsets = int(get(cfg, "quality.kid_subsets"))
    repeats = int(get(cfg, "quality.realfake_repeats"))
    k_values = [str(k) for k in (args.k or get(data_cfg, "splits.k_values"))]
    if args.dry_run:
        k_values, subsets, repeats = k_values[:1], 2, 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_feats = {
        d: inception_features(load_crops(held_out_real(splits, cat_root, d), crop_px), device)
        for d in defects
    }
    for k in k_values:
        cp_dir = ensure_copy_paste(
            splits,
            cat_root,
            k,
            seed,
            n_cp,
            det_cfg,
            work_dir / "copy_paste" / f"k{k}_s{seed}_n{n_cp}",
        )
        for defect in defects:
            unit = syn_root / f"k{k}" / defect
            done_file = unit / "done.json"
            done = json.loads(done_file.read_text()) if done_file.is_file() else {}
            sets = {
                "synthetic": set_pairs(syn_root / f"k{k}", defect, n_syn),
                "copy_paste": set_pairs(cp_dir, defect, n_cp),
            }
            for method, pairs in sets.items():
                run_id = f"{category}-quality-{method}-{defect}-k{k}"
                if not pairs:
                    print(f"[quality] {run_id}: no images, skipping")
                    continue
                if not args.dry_run and run_exists(csv_path, run_id):
                    print(f"[quality] {run_id} already in {csv_path}; skipping")
                    continue
                crops = load_crops(pairs, crop_px)
                feats = inception_features(crops, device)
                real = real_feats[defect]
                kid_mean, kid_std = kid(real, feats, len(real), subsets, seed)
                acc, acc_std = realfake_accuracy(real, feats, repeats, seed)
                row = {
                    "run_id": run_id,
                    "seed": seed,
                    "category": category,
                    "method": method,
                    "defect": defect,
                    "k": k,
                    "n_real": len(real),
                    "n_fake": len(feats),
                    "kid_mean": round(kid_mean, 5),
                    "kid_std": round(kid_std, 5),
                    "realfake_acc": round(acc, 4),
                    "realfake_acc_std": round(acc_std, 4),
                    "accepted": done.get("accepted", "") if method == "synthetic" else "",
                    "attempted": done.get("attempted", "") if method == "synthetic" else "",
                }
                print(f"[quality] {json.dumps(row)}")
                if not args.dry_run:
                    append_result(csv_path, row)
                if method == "synthetic":
                    grid_dir.mkdir(parents=True, exist_ok=True)
                    size = int(get(cfg, "quality.grid_size"))
                    grid = sample_grid(crops, size, seed)
                    cv2.imwrite(str(grid_dir / f"k{k}_{defect}.png"), grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
