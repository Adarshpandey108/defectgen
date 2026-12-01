"""Baseline for Phase 7: captions written by a RULE from the detector's own masks.

For each K = 5 detector (real-only and real + GenAI, 3 seeds each, the Phase 4 runs), caption
every real test image with the same rule used to make the training captions:
    top-confidence class -> type; union of that class's masks -> size and location;
    no detection -> "No defect."
The VLM is worth its cost only if it beats this. Rows go to results/vlm.csv
(method detector_real / detector_synthetic).

Usage:
    python -m defectgen.vlm.detector_captions
    python -m defectgen.vlm.detector_captions --dry-run   # one model, 4 images, no CSV
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from defectgen.config import get, load_config
from defectgen.data.download import category_root
from defectgen.data.splits import load_splits
from defectgen.demo.build import find_weights
from defectgen.results import append_result, read_rows, run_exists
from defectgen.vlm.captions import CaptionParams, accuracy, describe
from defectgen.vlm.data import caption_params, eval_items


def caption_from_result(result: Any, names: dict[int, str], params: CaptionParams) -> str:
    """Rule caption from one Ultralytics result (masks at the original image size)."""
    if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
        return describe(None, None, params)
    cls = result.boxes.cls.cpu().numpy().astype(int)
    conf = result.boxes.conf.cpu().numpy()
    top = int(cls[int(np.argmax(conf))])
    masks = result.masks.data.cpu().numpy() > 0.5
    union = masks[cls == top].any(axis=0)
    return describe(names[top], union, params)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results-csv", type=Path, default=None)
    p.add_argument("--detector-csv", type=Path, default=Path("results/detector.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/vlm_runs"))
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--config", default="vlm")
    p.add_argument("--data-config", default="data")
    p.add_argument("--demo-config", default="demo")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    args = parse_args(argv)
    cfg, data_cfg, demo_cfg = (
        load_config(args.config),
        load_config(args.data_config),
        load_config(args.demo_config),
    )
    k, category = str(get(cfg, "k")), str(get(data_cfg, "category"))
    n_syn = int(get(cfg, "n_synthetic"))
    csv_path = args.results_csv or Path(get(cfg, "paths.results_csv"))
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(Path(get(data_cfg, "paths.splits_file")))
    params = caption_params(splits, cat_root, k, cfg)
    test = eval_items(splits, "test", cat_root, params)
    weight_dirs = [Path(d) for d in get(demo_cfg, "paths.weights_dirs")]
    det_rows = read_rows(args.detector_csv)
    conf = float(get(demo_cfg, "detect.conf"))
    imgsz = int(get(demo_cfg, "detect.imgsz"))
    runs = [
        r
        for r in det_rows
        if str(r["k"]) == k
        and (r["method"], int(r.get("n_synthetic") or 0)) in {("real", 0), ("synthetic", n_syn)}
    ]
    if args.dry_run:
        runs, test = runs[:1], test[:4]
    for det in sorted(runs, key=lambda r: r["run_id"]):
        method = f"detector_{det['method']}"
        run_id = f"{category}-vlm-{method}-k{k}-syn{det['n_synthetic'] or 0}-s{det['seed']}"
        if not args.dry_run and run_exists(csv_path, run_id):
            print(f"[vlm-baseline] {run_id} already in {csv_path}; skipping")
            continue
        model = YOLO(str(find_weights(det["run_id"], weight_dirs)))
        preds = []
        for item in test:
            res = model.predict(
                str(item.image), imgsz=imgsz, conf=conf, retina_masks=True, verbose=False
            )[0]
            preds.append(caption_from_result(res, model.names, params))
        acc = accuracy(preds, [i.caption for i in test])
        row = {
            "run_id": run_id,
            "seed": det["seed"],
            "category": category,
            "method": method,
            "k": k,
            "n_synthetic": det["n_synthetic"] or 0,
            "n_train_unique": det.get("n_train_images", ""),
            "epoch_images": "",
            "epochs": "",
            "best_epoch": det.get("best_epoch", ""),
            "val_type_acc": "",
            "val_loc_acc": "",
            **{f"test_{m}": round(v, 4) for m, v in acc.items()},
            "n_test": len(test),
            "train_minutes": "",
            "model": det["run_id"],
        }
        print(f"[vlm-baseline] {json.dumps(row)}")
        if args.dry_run:
            continue
        out = args.out_dir / run_id
        out.mkdir(parents=True, exist_ok=True)
        with (out / "test_predictions.jsonl").open("w") as fh:
            for item, pred in zip(test, preds, strict=True):
                rel = str(item.image.relative_to(cat_root))
                fh.write(json.dumps({"image": rel, "truth": item.caption, "pred": pred}) + "\n")
        append_result(csv_path, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
