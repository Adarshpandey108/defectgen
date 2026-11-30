"""Train + evaluate ONE detector run and append its metrics to a results CSV.

A run = (method, K, n_synthetic, seed). Detector settings come from configs/detector.yaml and
are identical for every run; only the training data changes (protocol rule 4).

Methods:
    real        K real defects per type
    copy_paste  real + copy-paste images (cut from the same K real defects)
    synthetic   real + GenAI synthetic images (Phase 3 output, generated from regime K)
    both        real + copy-paste + synthetic

Val is used for early stopping / model selection; test is evaluated once, at the end.

Equal training budget: the train list is resampled to `model.epoch_images` entries (small sets
repeated, remainder drawn at random with the run seed), so a 15-image run and a 1,500-image run
get the same number of optimizer steps per epoch, the same epochs and the same early stopping.

Usage:
    python -m defectgen.detect.train_eval --method real --k 3 --seed 0
    python -m defectgen.detect.train_eval --method copy_paste --k all --seed 2
    python -m defectgen.detect.train_eval --method synthetic --k 3 --seed 0 \
        --synthetic-dir /path/to/synthetic/k3 --n-synthetic 100
    python -m defectgen.detect.train_eval --method real --k 3 --seed 0 --dry-run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from defectgen.config import get, load_config
from defectgen.data.copy_paste import CopyPasteParams, generate_copy_paste
from defectgen.data.download import category_root
from defectgen.data.splits import GOOD, Splits, k_train_images, load_splits, mask_path_for
from defectgen.data.to_yolo import Sample, write_yolo_dataset
from defectgen.results import append_result, run_exists
from defectgen.seed import seed_everything

METHODS = ("real", "copy_paste", "synthetic", "both")


class LeakageError(AssertionError):
    """A val/test image (or a set built for another K) reached the training data."""


def run_id_for(category: str, method: str, k: str, n_cp: int, n_syn: int, seed: int) -> str:
    return f"{category}-{method}-k{k}-cp{n_cp}-syn{n_syn}-s{seed}"


def real_sample(cat_root: Path, rel_image: str, class_name: str | None) -> Sample:
    """Sample for an MVTec image; clean (`good`) images get no mask."""
    defect_dir, stem = Path(rel_image).parent.name, Path(rel_image).stem
    mask = None if class_name is None else cat_root / mask_path_for(rel_image)
    return Sample(f"{defect_dir}_{stem}", cat_root / rel_image, mask, class_name)


def eval_samples(splits: Splits, cat_root: Path, split: str) -> list[Sample]:
    """Real defect images + real clean images for val or test. Never synthetic."""
    samples = []
    for defect, images in splits[split].items():
        cls = None if defect == GOOD else defect
        samples += [real_sample(cat_root, img, cls) for img in images]
    return samples


def train_real_samples(splits: Splits, cat_root: Path, k: str) -> list[Sample]:
    return [
        real_sample(cat_root, img, defect)
        for defect, images in k_train_images(splits, k).items()
        for img in images
    ]


def load_extra_set(set_dir: Path, defect_types: list[str], n_per_type: int) -> list[Sample]:
    """First `n_per_type` (sorted, so 50 is inside 100 is inside 200) images per type."""
    samples = []
    for defect in defect_types:
        img_dir = set_dir / defect / "images"
        files = sorted(img_dir.glob("*.png"))[:n_per_type]
        if len(files) < n_per_type:
            raise ValueError(f"{img_dir} has {len(files)} images, need {n_per_type}")
        samples += [
            Sample(f"{set_dir.name}_{f.stem}", f, set_dir / defect / "masks" / f.name, defect)
            for f in files
        ]
    return samples


def check_synthetic_manifest(set_dir: Path, k: str) -> None:
    """If the set has a manifest, it must have been generated from the same K regime."""
    manifest = set_dir / "manifest.json"
    if manifest.is_file():
        built_for = str(json.loads(manifest.read_text())["k"])
        if built_for != k:
            raise LeakageError(f"{set_dir} was generated for K={built_for}, run uses K={k}")


def assert_no_eval_leakage(samples: dict[str, list[Sample]]) -> None:
    """No training image may be a val or test image."""
    eval_paths = {s.image.resolve() for split in ("val", "test") for s in samples[split]}
    leaked = [s.image for s in samples["train"] if s.image.resolve() in eval_paths]
    if leaked:
        raise LeakageError(f"{len(leaked)} val/test images in train: {leaked[:3]}")


def resample_to_epoch(train: list[Sample], epoch_images: int, seed: int) -> list[Sample]:
    """Exactly `epoch_images` entries: whole copies of `train`, then a seeded random remainder.

    Copies get unique names (`<name>__r<i>`) because each becomes its own dataset file.
    """
    if not train:
        raise ValueError("empty training set")
    if len(train) > epoch_images:
        raise ValueError(
            f"{len(train)} training images > epoch_images={epoch_images}; raise "
            "model.epoch_images so every run gets the same budget"
        )
    copies, rest = divmod(epoch_images, len(train))
    out = list(train)
    out += [replace(s, name=f"{s.name}__r{c}") for c in range(1, copies) for s in train]
    extra = random.Random(f"{seed}:epoch").sample(train, rest)
    out += [replace(s, name=f"{s.name}__r{copies}") for s in extra]
    return out


def limit(samples: dict[str, list[Sample]], n: int) -> dict[str, list[Sample]]:
    """Dry run: keep `n` images per split."""
    return {split: items[:n] for split, items in samples.items()}


def build_run_samples(
    splits: Splits, cat_root: Path, k: str, extra_train: list[Sample]
) -> dict[str, list[Sample]]:
    samples = {
        "train": train_real_samples(splits, cat_root, k) + extra_train,
        "val": eval_samples(splits, cat_root, "val"),
        "test": eval_samples(splits, cat_root, "test"),
    }
    assert_no_eval_leakage(samples)
    return samples


def ensure_copy_paste(
    splits: Splits, cat_root: Path, k: str, seed: int, per_type: int, cfg: dict[str, Any], out: Path
) -> Path:
    """Generate copy-paste images from the K train defects (cached per K and seed)."""
    if (out / "done.json").is_file():
        return out
    sources = {
        defect: [(cat_root / img, cat_root / mask_path_for(img)) for img in images]
        for defect, images in k_train_images(splits, k).items()
    }
    clean = [cat_root / p for p in splits["train_good"]]
    out.mkdir(parents=True, exist_ok=True)
    written = generate_copy_paste(
        sources, clean, per_type, out, seed, CopyPasteParams.from_config(cfg)
    )
    (out / "manifest.json").write_text(json.dumps({"k": k, "seed": seed, "method": "copy_paste"}))
    (out / "done.json").write_text(json.dumps(written))
    return out


def epochs_run(trainer: Any) -> tuple[int | str, int | str]:
    """(epochs actually trained, best epoch on val) from an ultralytics trainer, 1-based."""
    trained = getattr(trainer, "epoch", None)
    best = getattr(getattr(trainer, "stopper", None), "best_epoch", None)
    return (
        "" if trained is None else int(trained) + 1,
        "" if best is None else int(best),
    )


def train_and_evaluate(
    data_yaml: Path, cfg: dict[str, Any], seed: int, run_dir: Path, epochs: int
) -> dict[str, Any]:
    """Train with early stopping on val, then evaluate best weights on val and test."""
    from ultralytics import YOLO  # heavy import, only needed on the GPU box

    m = get(cfg, "model")
    model = YOLO(m["weights"])
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=m["imgsz"],
        batch=m["batch"],
        patience=m["patience"],
        optimizer=m["optimizer"],
        lr0=m["lr0"],
        workers=m["workers"],
        deterministic=m["deterministic"],
        amp=m["amp"],
        seed=seed,
        project=str(run_dir),
        name="train",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    best = YOLO(str(Path(model.trainer.save_dir) / "weights" / "best.pt"))
    out: dict[str, Any] = {}
    out["epochs_trained"], out["best_epoch"] = epochs_run(model.trainer)
    for split in ("val", "test"):
        metrics = best.val(
            data=str(data_yaml),
            split=split,
            imgsz=m["imgsz"],
            batch=m["batch"],
            project=str(run_dir),
            name=f"eval_{split}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        out[f"{split}_mask_map50"] = round(float(metrics.seg.map50), 5)
        out[f"{split}_mask_map50_95"] = round(float(metrics.seg.map), 5)
        if split == "test":
            names = metrics.names
            for idx, ap in zip(metrics.seg.ap_class_index, metrics.seg.ap50, strict=True):
                out[f"test_ap50_{names[int(idx)]}"] = round(float(ap), 5)
    out["best_weights"] = str(best.ckpt_path)
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--k", required=True, help="3, 5 or all")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--synthetic-dir", type=Path, default=None, help="Phase 3 set for this K")
    p.add_argument("--n-synthetic", type=int, default=0, help="synthetic images per type")
    p.add_argument("--results-csv", type=Path, default=None, help="default: paths.baseline_csv")
    p.add_argument("--work-dir", type=Path, default=None, help="override paths.work_dir")
    p.add_argument("--data-root", type=Path, default=None, help="override data paths.data_root")
    p.add_argument("--splits", type=Path, default=None, help="override data paths.splits_file")
    p.add_argument("--data-config", default="data")
    p.add_argument("--detector-config", default="detector")
    p.add_argument("--dry-run", action="store_true", help="2 epochs on 4 images per split")
    return p.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    uses_syn = args.method in ("synthetic", "both")
    if uses_syn and (args.synthetic_dir is None or args.n_synthetic <= 0):
        raise SystemExit(f"--method {args.method} needs --synthetic-dir and --n-synthetic > 0")
    if not uses_syn and args.n_synthetic:
        raise SystemExit(f"--n-synthetic is only valid with synthetic/both, not {args.method}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)
    data_cfg, cfg = load_config(args.data_config), load_config(args.detector_config)
    k, seed = str(args.k), args.seed
    category = get(data_cfg, "category")
    defect_types = list(get(data_cfg, "defect_types"))
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(args.splits or Path(get(data_cfg, "paths.splits_file")))
    work_dir = args.work_dir or Path(get(cfg, "paths.work_dir"))

    uses_cp = args.method in ("copy_paste", "both")
    n_cp = int(get(cfg, "copy_paste.per_type")) if uses_cp else 0
    if args.dry_run:
        n_cp = min(n_cp, int(get(cfg, "dry_run.images_per_split")))
    run_id = run_id_for(category, args.method, k, n_cp, args.n_synthetic, seed)
    csv_path = args.results_csv or Path(get(cfg, "paths.baseline_csv"))
    if args.dry_run:
        csv_path = Path(get(cfg, "paths.dry_run_csv"))
        run_id = f"dryrun-{run_id}-{int(time.time())}"
    elif run_exists(csv_path, run_id):
        print(f"[train_eval] {run_id} already in {csv_path}; skipping (resume).")
        return 0

    seed_everything(seed, deterministic=bool(get(cfg, "model.deterministic")))
    extra: list[Sample] = []
    if uses_cp:
        cp_dir = work_dir / "copy_paste" / f"k{k}_s{seed}_n{n_cp}"
        ensure_copy_paste(splits, cat_root, k, seed, n_cp, cfg, cp_dir)
        extra += load_extra_set(cp_dir, defect_types, n_cp)
    if args.method in ("synthetic", "both"):
        check_synthetic_manifest(args.synthetic_dir, k)
        extra += load_extra_set(args.synthetic_dir, defect_types, args.n_synthetic)

    samples = build_run_samples(splits, cat_root, k, extra)
    epochs = int(get(cfg, "model.epochs"))
    epoch_images = int(get(cfg, "model.epoch_images"))
    if args.dry_run:
        samples = limit(samples, int(get(cfg, "dry_run.images_per_split")))
        epochs = int(get(cfg, "dry_run.epochs"))
        epoch_images = int(get(cfg, "dry_run.epoch_images"))
    n_unique = len(samples["train"])
    samples["train"] = resample_to_epoch(samples["train"], epoch_images, seed)

    run_dir = work_dir / "detector" / run_id
    data_yaml = write_yolo_dataset(
        samples,
        defect_types,
        run_dir / "dataset",
        float(get(cfg, "labels.min_polygon_area_px")),
        link=bool(get(cfg, "labels.link_images")),
    )
    print(
        f"[train_eval] {run_id}: train={n_unique} unique -> {len(samples['train'])}/epoch "
        f"val={len(samples['val'])} "
        f"test={len(samples['test'])} epochs={epochs} seed={seed}"
    )
    started = time.time()
    metrics = train_and_evaluate(data_yaml, cfg, seed, run_dir, epochs)
    row = {
        "run_id": run_id,
        "seed": seed,
        "category": category,
        "method": args.method,
        "k": k,
        "n_copy_paste": n_cp,
        "n_synthetic": args.n_synthetic,
        "n_train_images": n_unique,
        "epoch_images": epoch_images,
        "model": get(cfg, "model.weights"),
        "imgsz": get(cfg, "model.imgsz"),
        "epochs": epochs,
        "epochs_trained": metrics["epochs_trained"],
        "best_epoch": metrics["best_epoch"],
        "val_mask_map50": metrics["val_mask_map50"],
        "val_mask_map50_95": metrics["val_mask_map50_95"],
        "test_mask_map50": metrics["test_mask_map50"],
        "test_mask_map50_95": metrics["test_mask_map50_95"],
        **{f"test_ap50_{d}": metrics.get(f"test_ap50_{d}", "") for d in defect_types},
        "train_minutes": round((time.time() - started) / 60, 2),
        "best_weights": metrics["best_weights"],
    }
    append_result(csv_path, row)
    print(
        f"[train_eval] appended {run_id} to {csv_path}: "
        f"test mask mAP50={row['test_mask_map50']} mAP50-95={row['test_mask_map50_95']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
