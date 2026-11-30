"""Generate synthetic defects for one (defect type, K) with that K's inpainting LoRA (Phase 3).

Per attempt: pick a clean `train/good` image and a native-scale crop (same 448-640 px range the
LoRA was trained on), make a mask from the K train masks (augmented) or a random blob of the same
size, inpaint the 512 px crop, paste it back inside the inpaint region only, refine the label to
the pixels that really changed, and accept or reject the sample.

Leakage rules enforced here: only `train/good` images and the K train MASKS of this type are ever
read (every read goes through a guard), and the output manifest records K so the detector refuses
to mix sets across regimes.

Output (layout read by detect/train_eval.py --synthetic-dir <output>/k<K>):
    <output>/k<K>/manifest.json
    <output>/k<K>/<defect>/images/syn_<defect>_NNNN.png   accepted, in acceptance order
    <output>/k<K>/<defect>/masks/syn_<defect>_NNNN.png    refined label (255 = defect)
    <output>/k<K>/<defect>/samples.jsonl                  one line per attempt (accepted or not)
    <output>/k<K>/<defect>/rejected/*.png                 first rejected samples, for inspection
    <output>/k<K>/<defect>/done.json                      written last: the unit is complete

Usage:
    python -m defectgen.gen.generate --defect glue --k 3
    python -m defectgen.gen.generate --defect glue --k 3 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get, load_config
from defectgen.data.download import category_root
from defectgen.data.lora_examples import clean_images, dilate, prompt_for, training_pairs
from defectgen.data.masks import MaskParams, sample_mask
from defectgen.data.refine import (
    Decision,
    RefineParams,
    changed_pixels,
    composite,
    judge,
    leak_fraction,
    refine_label,
)
from defectgen.data.splits import Splits, load_splits
from defectgen.results import append_result
from defectgen.viz import make_grid, overlay_mask

# (crops 512 BGR, inpaint masks 512 bool, seeds) -> raw 512 BGR outputs
InpaintFn = Callable[[list[np.ndarray], list[np.ndarray], list[int]], list[np.ndarray]]


class GenerationLeakageError(AssertionError):
    """Generation tried to read a file that is not a train/good image or a K train mask."""


class GuardedReader:
    """Reads images, but only from an allow-list. Records every path it was asked for."""

    def __init__(self, allowed: set[Path]) -> None:
        self.allowed = {p.resolve() for p in allowed}
        self.opened: list[Path] = []

    def __call__(self, path: Path) -> np.ndarray:
        self.opened.append(path)
        if path.resolve() not in self.allowed:
            raise GenerationLeakageError(
                f"refusing to read {path}: not a train/good image or a K train mask"
            )
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        return image


@dataclass(frozen=True)
class GenSettings:
    defect: str
    k: str
    n_accept: int
    max_attempts: int
    batch_size: int
    seed: int
    resolution: int
    crop_px_range: tuple[int, int]
    mask_dilate_px: int
    save_rejected: int


@dataclass(frozen=True)
class Attempt:
    index: int
    seed: int
    clean_path: Path
    top: int
    left: int
    crop_px: int
    mask: np.ndarray  # crop_px x crop_px, native scale, requested defect shape
    mask_kind: str
    mask_source: Path


def attempt_seed(base_seed: int, k: str, defect: str, index: int) -> int:
    """Seed per attempt, independent of batching, so any sample can be regenerated alone."""
    return random.Random(f"{base_seed}:{k}:{defect}:{index}").getrandbits(31)


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image[..., :3] if image.shape[2] == 4 else image


def plan_attempt(
    index: int,
    settings: GenSettings,
    cleans: list[Path],
    train_masks: list[np.ndarray],
    mask_paths: list[Path],
    read: Callable[[Path], np.ndarray],
    params: MaskParams,
) -> tuple[Attempt, np.ndarray]:
    seed = attempt_seed(settings.seed, settings.k, settings.defect, index)
    rng = np.random.default_rng(seed)
    clean_path = cleans[int(rng.integers(0, len(cleans)))]
    clean = to_bgr(read(clean_path))
    h, w = clean.shape[:2]
    lo, hi = settings.crop_px_range
    crop_px = min(int(rng.integers(lo, hi + 1)), h, w)
    top, left = int(rng.integers(0, h - crop_px + 1)), int(rng.integers(0, w - crop_px + 1))
    mask, kind, idx = sample_mask(train_masks, crop_px, rng, params)
    attempt = Attempt(index, seed, clean_path, top, left, crop_px, mask, kind, mask_paths[idx])
    return attempt, clean


def model_inputs(
    attempt: Attempt, clean: np.ndarray, resolution: int, dilate_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """512 px crop + dilated inpaint mask, exactly like the LoRA's training examples."""
    t, left, c = attempt.top, attempt.left, attempt.crop_px
    crop = cv2.resize(clean[t : t + c, left : left + c], (resolution, resolution), cv2.INTER_AREA)
    mask = cv2.resize(attempt.mask.astype(np.uint8), (resolution, resolution), cv2.INTER_NEAREST)
    return crop, dilate(mask > 0, dilate_px)


def finish_attempt(
    attempt: Attempt,
    clean: np.ndarray,
    crop512: np.ndarray,
    inpaint512: np.ndarray,
    raw512: np.ndarray,
    params: RefineParams,
) -> tuple[np.ndarray, np.ndarray, Decision]:
    """Paste back, refine the label, judge. Returns (full image, full label, decision).

    Change is measured at 512 px between the model output and the SAME resized clean crop, so
    resampling (native -> 512 -> native) is never mistaken for painted defect.
    """
    t, left, c = attempt.top, attempt.left, attempt.crop_px
    up = lambda m: cv2.resize(m.astype(np.uint8), (c, c), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
    leak = leak_fraction(crop512, raw512, inpaint512, params)
    blended512 = composite(crop512, raw512, inpaint512, params.feather_px)
    label512 = refine_label(crop512, blended512, inpaint512, params)
    changed512 = changed_pixels(crop512, blended512, inpaint512, params)
    region, label_crop = up(inpaint512), up(label512)
    painted = cv2.resize(raw512, (c, c), interpolation=cv2.INTER_CUBIC)
    crop_out = composite(clean[t : t + c, left : left + c], painted, region, params.feather_px)
    label_crop &= region
    changed_crop = up(changed512) & region
    decision = judge(label_crop, changed_crop, attempt.mask, leak, params)
    image = clean.copy()
    image[t : t + c, left : left + c] = crop_out
    label = np.zeros(clean.shape[:2], bool)
    label[t : t + c, left : left + c] = label_crop
    return image, label, decision


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def generate_unit(
    settings: GenSettings,
    splits: Splits,
    cat_root: Path,
    out_dir: Path,
    inpaint: InpaintFn,
    mask_params: MaskParams,
    refine_params: RefineParams,
    reader: GuardedReader | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Generate until `n_accept` samples pass the filter or `max_attempts` is reached.

    Writes into a temporary folder that is renamed to `out_dir` only when the unit finishes.
    """
    pairs = training_pairs(splits, cat_root, settings.defect, settings.k)  # K train only
    mask_paths = [m for _, m in pairs]
    cleans = clean_images(splits, cat_root)  # train/good only
    read = reader or GuardedReader(set(cleans) | set(mask_paths))
    train_masks = [read(p) > 0 for p in mask_paths]

    tmp = out_dir.with_name(f".{out_dir.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ("images", "masks", "rejected"):
        (tmp / sub).mkdir(parents=True)
    reasons: Counter[str] = Counter()
    accepted = attempted = rejected_saved = 0
    started = time.time()
    with (tmp / "samples.jsonl").open("w") as jsonl:
        while accepted < settings.n_accept and attempted < settings.max_attempts:
            stop = min(attempted + settings.batch_size, settings.max_attempts)
            plans = [
                plan_attempt(i, settings, cleans, train_masks, mask_paths, read, mask_params)
                for i in range(attempted, stop)
            ]
            inputs = [
                model_inputs(a, clean, settings.resolution, settings.mask_dilate_px)
                for a, clean in plans
            ]
            seeds = [a.seed for a, _ in plans]
            raws = inpaint([c for c, _ in inputs], [m for _, m in inputs], seeds)
            for (attempt, clean), (crop512, inpaint512), raw in zip(
                plans, inputs, raws, strict=True
            ):
                attempted += 1
                image, label, d = finish_attempt(
                    attempt, clean, crop512, inpaint512, raw, refine_params
                )
                reasons[d.reason] += 1
                name = ""
                if d.accepted:
                    name = f"syn_{settings.defect}_{accepted:04d}.png"
                    cv2.imwrite(str(tmp / "images" / name), image)
                    cv2.imwrite(str(tmp / "masks" / name), label.astype(np.uint8) * 255)
                    accepted += 1
                elif rejected_saved < settings.save_rejected:
                    preview = [overlay_mask(crop512, inpaint512), raw]
                    path = tmp / "rejected" / f"{attempt.index:04d}_{d.reason}.png"
                    cv2.imwrite(str(path), make_grid(preview, cols=2, tile=256))
                    rejected_saved += 1
                record = {
                    "attempt": attempt.index,
                    "seed": attempt.seed,
                    "file": name,
                    **d.__dict__,
                    "clean": _rel(attempt.clean_path, cat_root),
                    "mask_kind": attempt.mask_kind,
                    "mask_source": _rel(attempt.mask_source, cat_root),
                    "crop": [attempt.top, attempt.left, attempt.crop_px],
                }
                jsonl.write(json.dumps(record) + "\n")
                if accepted >= settings.n_accept:
                    break
            if attempted % (settings.batch_size * 10) < settings.batch_size or (
                accepted >= settings.n_accept
            ):
                log(
                    f"[generate] {settings.defect} K={settings.k}: {accepted} accepted / "
                    f"{attempted} attempts ({(time.time() - started) / 60:.1f} min) {dict(reasons)}"
                )
    summary = {
        "defect": settings.defect,
        "k": settings.k,
        "accepted": accepted,
        "attempted": attempted,
        "accept_rate": round(accepted / max(attempted, 1), 4),
        "reasons": dict(reasons),
        "minutes": round((time.time() - started) / 60, 2),
        "complete": accepted >= settings.n_accept,
    }
    (tmp / "done.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    return summary


def write_manifest(set_dir: Path, info: dict[str, Any]) -> None:
    """K-level manifest (atomic write: several defect jobs of one K may finish together)."""
    set_dir.mkdir(parents=True, exist_ok=True)
    tmp = set_dir / f".manifest.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    os.replace(tmp, set_dir / "manifest.json")


def is_done(out_dir: Path) -> bool:
    return (out_dir / "done.json").is_file()


def lora_dir_for(lora_root: Path, k: str, defect: str) -> Path:
    path = lora_root / f"k{k}" / defect / "final"
    if not (path / "pytorch_lora_weights.safetensors").is_file():
        raise FileNotFoundError(f"No trained LoRA at {path}")
    return path


def make_inpainter(
    base_model: str, lora_dir: Path, prompt: str, steps: int, guidance: float, resolution: int
) -> InpaintFn:
    """SD inpainting + this unit's LoRA, fp16 on GPU. Heavy imports stay inside."""
    import torch
    from PIL import Image

    from defectgen.gen.train_lora import build_pipeline, load_models

    on_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if on_cuda else "cpu")
    dtype = torch.float16 if on_cuda else torch.float32
    pipe = build_pipeline(load_models(base_model, device, dtype), base_model)
    pipe.load_lora_weights(str(lora_dir), weight_name="pytorch_lora_weights.safetensors")
    pipe.to(device)

    def inpaint(
        crops: list[np.ndarray], masks: list[np.ndarray], seeds: list[int]
    ) -> list[np.ndarray]:
        images = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        mask_images = [Image.fromarray(m.astype(np.uint8) * 255) for m in masks]
        generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        with torch.no_grad():
            out = pipe(
                prompt=[prompt] * len(crops),
                image=images,
                mask_image=mask_images,
                height=resolution,
                width=resolution,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generators,
            ).images
        return [cv2.cvtColor(np.asarray(o), cv2.COLOR_RGB2BGR) for o in out]

    return inpaint


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--defect", required=True)
    p.add_argument("--k", required=True, help="3, 5 or all")
    p.add_argument("--lora-root", type=Path, default=None, help="default: paths.lora_root")
    p.add_argument("--output-dir", type=Path, default=None, help="default: paths.output_dir")
    p.add_argument("--results-csv", type=Path, default=None, help="default: paths.generation_csv")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--base-model", default=None, help="override lora.yaml base_model")
    p.add_argument("--force", action="store_true", help="regenerate even if done.json exists")
    p.add_argument("--images-per-type", type=int, default=None, help="override (calibration)")
    p.add_argument("--max-attempts", type=int, default=None, help="override (calibration)")
    p.add_argument("--config", default="generate")
    p.add_argument("--lora-config", default="lora")
    p.add_argument("--data-config", default="data")
    p.add_argument("--dry-run", action="store_true", help="2 denoising steps, a few images")
    return p.parse_args(argv)


def settings_from(
    args: argparse.Namespace, cfg: dict[str, Any], lora_cfg: dict[str, Any]
) -> tuple[GenSettings, int]:
    dry = args.dry_run
    lo, hi = get(lora_cfg, "augment.crop_px_range")
    pick = lambda key: get(cfg, f"dry_run.{key}") if dry else None  # noqa: E731
    settings = GenSettings(
        defect=args.defect,
        k=str(args.k),
        n_accept=int(
            args.images_per_type or pick("images_per_type") or get(cfg, "images_per_type")
        ),
        max_attempts=int(
            args.max_attempts or pick("max_attempts_per_type") or get(cfg, "max_attempts_per_type")
        ),
        batch_size=int(pick("batch_size") or get(cfg, "sampling.batch_size")),
        seed=int(get(cfg, "sampling.seed")),
        resolution=int(get(lora_cfg, "resolution")),
        crop_px_range=(int(lo), int(hi)),
        mask_dilate_px=int(get(lora_cfg, "augment.mask_dilate_px")),
        save_rejected=int(get(cfg, "refine.save_rejected")),
    )
    steps = int(pick("num_inference_steps") or get(cfg, "sampling.num_inference_steps"))
    return settings, steps


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, lora_cfg = load_config(args.config), load_config(args.lora_config)
    data_cfg = load_config(args.data_config)
    if args.defect not in get(data_cfg, "defect_types"):
        raise SystemExit(f"unknown defect {args.defect!r}")
    settings, steps = settings_from(args, cfg, lora_cfg)
    category = get(data_cfg, "category")
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(args.splits or Path(get(data_cfg, "paths.splits_file")))
    output_dir = args.output_dir or Path(get(cfg, "paths.output_dir"))
    if args.dry_run:
        output_dir = output_dir / "_dryrun"
    set_dir = output_dir / f"k{settings.k}"
    out_dir = set_dir / settings.defect
    if is_done(out_dir) and not args.force:
        print(f"[generate] {out_dir} already complete; skipping (use --force to redo).")
        return 0

    base_model = args.base_model or str(get(lora_cfg, "base_model"))
    lora_root = args.lora_root or Path(get(cfg, "paths.lora_root"))
    lora_dir = lora_dir_for(lora_root, settings.k, args.defect)
    prompt = prompt_for(lora_cfg, args.defect)
    guidance = float(get(cfg, "sampling.guidance_scale"))
    print(
        f"[generate] {args.defect} K={settings.k}: target {settings.n_accept} accepted "
        f"(max {settings.max_attempts} attempts), {steps} steps, lora={lora_dir}"
    )
    inpaint = make_inpainter(base_model, lora_dir, prompt, steps, guidance, settings.resolution)
    summary = generate_unit(
        settings,
        splits,
        cat_root,
        out_dir,
        inpaint,
        MaskParams.from_config(cfg),
        RefineParams.from_config(cfg),
    )
    write_manifest(
        set_dir,
        {
            "k": settings.k,
            "method": "synthetic",
            "category": category,
            "base_model": base_model,
            "prompt_template": get(lora_cfg, "prompt_template"),
            "steps": steps,
            "guidance_scale": guidance,
            "seed": settings.seed,
            "dry_run": args.dry_run,
        },
    )
    print(f"[generate] done: {json.dumps(summary)}")

    run_id = f"{category}-gen-{args.defect}-k{settings.k}-s{settings.seed}"
    csv_path = args.results_csv or Path(get(cfg, "paths.generation_csv"))
    if args.dry_run:
        csv_path = Path(get(cfg, "paths.dry_run_csv"))
        run_id = f"dryrun-{run_id}-{int(time.time())}"
    reasons = summary["reasons"]
    append_result(
        csv_path,
        {
            "run_id": run_id,
            "seed": settings.seed,
            "category": category,
            "defect": args.defect,
            "k": settings.k,
            "accepted": summary["accepted"],
            "attempted": summary["attempted"],
            "accept_rate": summary["accept_rate"],
            "complete": summary["complete"],
            "rejected_too_little_change": reasons.get("too_little_change", 0),
            "rejected_leak": reasons.get("leak_outside_mask", 0),
            "rejected_empty_label": reasons.get("empty_label", 0),
            "steps": steps,
            "guidance_scale": guidance,
            "minutes": summary["minutes"],
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
