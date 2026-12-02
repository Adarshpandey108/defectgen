"""Fine-tune Florence-2-base to caption leather defects, then score it on real test images.

One run = (method, seed). Methods (configs/vlm.yaml):
    real       K real train defects + clean train images
    synthetic  the same + the GenAI images generated for that K
Every run sees the same number of images per epoch. The epoch is chosen on VAL (type +
location accuracy); test is captioned once at the end and appended to results/vlm.csv.

Usage:
    python -m defectgen.vlm.finetune --method synthetic --seed 0 \
        --synthetic-dir /path/to/synthetic/k5 --examples-dir app/assets/examples
    python -m defectgen.vlm.finetune --method real --seed 0 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from defectgen.config import get, load_config
from defectgen.data.download import category_root
from defectgen.data.splits import load_splits
from defectgen.results import append_result, run_exists
from defectgen.seed import seed_everything
from defectgen.vlm.captions import accuracy
from defectgen.vlm.data import Item, caption_params, epoch_order, eval_items, train_items


def run_id_for(category: str, method: str, k: str, n_syn: int, seed: int) -> str:
    return f"{category}-vlm-{method}-k{k}-syn{n_syn}-s{seed}"


def load_images(paths: list[Path]) -> list[Any]:
    from PIL import Image

    return [Image.open(p).convert("RGB") for p in paths]


def caption_images(
    model: Any, proc: Any, paths: list[Path], cfg: dict[str, Any], device: Any
) -> list[str]:
    import torch

    prompt = str(get(cfg, "prompt"))
    batch = int(get(cfg, "train.batch"))
    out: list[str] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = load_images(paths[i : i + batch])
            inp = proc(text=[prompt] * len(imgs), images=imgs, return_tensors="pt").to(device)
            ids = model.generate(
                input_ids=inp["input_ids"],
                pixel_values=inp["pixel_values"].to(model.dtype),
                max_new_tokens=int(get(cfg, "train.max_new_tokens")),
                num_beams=int(get(cfg, "train.num_beams")),
            )
            out += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return out


def score(
    model: Any, proc: Any, items: list[Item], cfg: dict[str, Any], device: Any
) -> tuple[dict[str, float], list[str]]:
    preds = caption_images(model, proc, [i.image for i in items], cfg, device)
    return accuracy(preds, [i.caption for i in items]), preds


def accum_steps(batch: int, micro_batch: int) -> int:
    """Gradient-accumulation steps so each optimizer step still sees `batch` images."""
    if batch < 1 or micro_batch < 1:
        raise ValueError(f"batch and micro_batch must be >= 1, got {batch}, {micro_batch}")
    return max(1, -(-batch // micro_batch))


def freeze_vision(model: Any) -> int:
    """Freeze the image encoder; returns how many parameters stay trainable."""
    for p in model.model.vision_tower.parameters():
        p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_step(
    model: Any,
    proc: Any,
    batch: list[Item],
    prompt: str,
    device: Any,
    scaler: Any,
    amp: bool,
    micro_batch: int,
) -> float:
    """Forward/backward over `batch` in chunks of `micro_batch`; returns the mean loss."""
    import torch

    chunks = [batch[i : i + micro_batch] for i in range(0, len(batch), micro_batch)]
    total = 0.0
    for chunk in chunks:
        imgs = load_images([i.image for i in chunk])
        inp = proc(text=[prompt] * len(chunk), images=imgs, return_tensors="pt").to(device)
        tok = proc.tokenizer([i.caption for i in chunk], return_tensors="pt", padding=True)
        labels = tok.input_ids.to(device)
        labels[labels == proc.tokenizer.pad_token_id] = -100
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = model(
                input_ids=inp["input_ids"], pixel_values=inp["pixel_values"], labels=labels
            ).loss
        weight = len(chunk) / len(batch)
        scaler.scale(loss * weight).backward()
        total += float(loss.detach()) * weight
    return total


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--method", required=True, choices=["real", "synthetic"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--synthetic-dir", type=Path, default=None, help="GenAI set for this K (k5 dir)")
    p.add_argument("--examples-dir", type=Path, default=None, help="demo images to caption too")
    p.add_argument("--results-csv", type=Path, default=None)
    p.add_argument(
        "--out-dir", type=Path, default=Path("results/vlm_runs"), help="per-run captions"
    )
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--config", default="vlm")
    p.add_argument("--data-config", default="data")
    p.add_argument("--dry-run", action="store_true", help="1 epoch, 4 images, tiny eval")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    args = parse_args(argv)
    cfg, data_cfg = load_config(args.config), load_config(args.data_config)
    k, category = str(get(cfg, "k")), str(get(data_cfg, "category"))
    n_syn = int(get(cfg, "n_synthetic")) if args.method == "synthetic" else 0
    run_id = run_id_for(category, args.method, k, n_syn, args.seed)
    csv_path = args.results_csv or Path(get(cfg, "paths.results_csv"))
    epochs, epoch_images = int(get(cfg, "train.epochs")), int(get(cfg, "train.epoch_images"))
    batch, n_eval = int(get(cfg, "train.batch")), None
    if args.dry_run:
        csv_path = Path(get(cfg, "paths.dry_run_csv"))
        epochs, epoch_images = (
            int(get(cfg, "dry_run.epochs")),
            int(get(cfg, "dry_run.epoch_images")),
        )
        batch, n_eval = int(get(cfg, "dry_run.batch")), int(get(cfg, "dry_run.eval_images"))
        cfg = {
            **cfg,
            "n_synthetic": int(get(cfg, "dry_run.n_synthetic")),
            "train": {**cfg["train"], "batch": batch, "num_beams": 1, "max_new_tokens": 8},
        }
        n_syn = int(cfg["n_synthetic"]) if args.method == "synthetic" else 0
        run_id = (
            f"dryrun-{run_id_for(category, args.method, k, n_syn, args.seed)}-{int(time.time())}"
        )
    elif run_exists(csv_path, run_id):
        print(f"[vlm] {run_id} already in {csv_path}; skipping (resume).")
        return 0

    seed_everything(args.seed)
    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(args.splits or Path(get(data_cfg, "paths.splits_file")))
    params = caption_params(splits, cat_root, k, cfg)
    train = train_items(splits, cat_root, k, args.method, cfg, params, args.synthetic_dir)
    val = eval_items(splits, "val", cat_root, params)[:n_eval]
    test = eval_items(splits, "test", cat_root, params)[:n_eval]
    print(
        f"[vlm] {run_id}: train={len(train)} ({len(train)} unique -> {epoch_images}/epoch) "
        f"val={len(val)} test={len(test)} size cuts={tuple(round(c, 5) for c in params.size_cuts)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(get(cfg, "train.amp")) and device.type == "cuda"
    proc = AutoProcessor.from_pretrained(str(get(cfg, "model")))
    # fp32 master weights: the checkpoint loads as fp16 by default, and AdamW on fp16 weights
    # turns them into NaN after one step. Speed comes from fp16 autocast + GradScaler instead.
    model = Florence2ForConditionalGeneration.from_pretrained(
        str(get(cfg, "model")), dtype=torch.float32
    ).to(device)
    micro_batch = min(int(get(cfg, "train.micro_batch")), batch)
    if bool(get(cfg, "train.freeze_vision")):
        print(f"[vlm] vision encoder frozen; {freeze_vision(model) / 1e6:.1f}M params train")
    print(f"[vlm] {batch} images/step = {accum_steps(batch, micro_batch)} x {micro_batch}")
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(get(cfg, "train.lr")),
        weight_decay=float(get(cfg, "train.weight_decay")),
    )
    scaler = torch.amp.GradScaler(enabled=amp)
    prompt = str(get(cfg, "prompt"))
    best: dict[str, Any] = {"score": -1.0}
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = epoch_order(train, epoch_images, args.seed, epoch)
        losses = []
        for i in range(0, len(order), batch):
            opt.zero_grad(set_to_none=True)
            losses.append(
                train_step(
                    model, proc, order[i : i + batch], prompt, device, scaler, amp, micro_batch
                )
            )
            scaler.step(opt)
            scaler.update()
        val_acc, _ = score(model, proc, val, cfg, device)
        val_score = (val_acc["type_acc"] + val_acc["loc_acc"]) / 2
        print(
            f"[vlm] epoch {epoch + 1}/{epochs} loss={sum(losses) / len(losses):.4f} "
            f"val type={val_acc['type_acc']:.3f} loc={val_acc['loc_acc']:.3f} score={val_score:.3f}"
        )
        if val_score > best["score"]:
            state = {n: t.detach().to("cpu", copy=True) for n, t in model.state_dict().items()}
            best = {"score": val_score, "epoch": epoch + 1, "val": val_acc, "state": state}
    model.load_state_dict(best["state"])
    test_acc, test_preds = score(model, proc, test, cfg, device)
    minutes = (time.time() - t0) / 60

    out_dir = args.out_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "test_predictions.jsonl").open("w") as fh:
        for item, pred in zip(test, test_preds, strict=True):
            rel = str(item.image.relative_to(cat_root))
            fh.write(json.dumps({"image": rel, "truth": item.caption, "pred": pred}) + "\n")
    if args.examples_dir:
        examples = sorted(args.examples_dir.glob("*.jpg"))
        caps = caption_images(model, proc, examples, cfg, device)
        (out_dir / "examples.json").write_text(
            json.dumps({p.name: c for p, c in zip(examples, caps, strict=True)}, indent=1)
        )

    row = {
        "run_id": run_id,
        "seed": args.seed,
        "category": category,
        "method": args.method,
        "k": k,
        "n_synthetic": n_syn,
        "n_train_unique": len(train),
        "epoch_images": epoch_images,
        "epochs": epochs,
        "best_epoch": best["epoch"],
        "val_type_acc": round(best["val"]["type_acc"], 4),
        "val_loc_acc": round(best["val"]["loc_acc"], 4),
        **{f"test_{m}": round(v, 4) for m, v in test_acc.items()},
        "n_test": len(test),
        "train_minutes": round(minutes, 2),
        "model": str(get(cfg, "model")),
    }
    append_result(csv_path, row)
    scores = {m: v for m, v in row.items() if m.startswith("test_")}
    print(f"[vlm] appended {run_id} to {csv_path}: {json.dumps(scores)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
