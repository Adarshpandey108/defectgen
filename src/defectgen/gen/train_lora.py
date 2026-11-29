"""LoRA fine-tuning of Stable Diffusion inpainting for ONE (defect_type, K) run.

Training signal: a real train-split defect crop, its (dilated) mask as the inpainting mask, and
the prompt "a photo of leather with sks <defect> defect". The UNet input is the standard
inpainting layout: [noisy latents (4) | mask (1) | masked-image latents (4)].

Memory (T4, 16 GB): fp16 frozen base weights, fp32 LoRA weights, gradient checkpointing,
8-bit AdamW, batch 1 with gradient accumulation, 512x512, text embeddings precomputed.

Outputs in <output_root>/k<K>/<defect>/:
    final/                       LoRA adapter (diffusers format, safetensors)
    checkpoints/step_XXXX/       adapter every `sampling.every_steps` (roll back if it overfits)
    samples/step_XXXX.png        row 1 = training crops, rest = new defects on clean images
    run_info.json                K, defect, the exact training images, time, peak memory

Usage:
    python -m defectgen.gen.train_lora --defect glue --k 3
    python -m defectgen.gen.train_lora --defect glue --k 3 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from defectgen.config import get, load_config
from defectgen.data.copy_paste import read_image
from defectgen.data.download import category_root
from defectgen.data.lora_examples import (
    AugmentParams,
    clean_images,
    make_sampling_input,
    make_training_example,
    prompt_for,
    training_pairs,
)
from defectgen.data.splits import load_splits
from defectgen.data.to_yolo import read_mask
from defectgen.results import append_result, run_exists
from defectgen.seed import seed_everything
from defectgen.viz import make_grid, overlay_mask


@dataclass
class RunSettings:
    defect: str
    k: str
    seed: int
    max_steps: int
    grad_accum: int
    sample_every: int
    num_samples: int
    sample_steps: int
    out_dir: Path
    dry_run: bool


# ----------------------------------------------------------------------------- torch helpers


def image_to_tensor(image_bgr: np.ndarray, torch: Any) -> Any:
    """uint8 BGR HxWx3 -> float tensor 1x3xHxW in [-1, 1] (RGB)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)


def mask_to_tensor(mask: np.ndarray, torch: Any) -> Any:
    """bool HxW -> float tensor 1x1xHxW (1 = repaint)."""
    return torch.from_numpy(mask.astype(np.float32))[None, None]


def _from_pretrained(cls: Any, base_model: str, subfolder: str, dtype: Any) -> Any:
    """Prefer the fp16 safetensors variant on GPU (half the download, no pickle); fall back."""
    import torch

    if dtype == torch.float16:
        try:
            return cls.from_pretrained(
                base_model, subfolder=subfolder, torch_dtype=dtype, variant="fp16"
            )
        except (OSError, ValueError) as err:
            print(
                f"[train_lora] no fp16 variant for {subfolder} ({type(err).__name__}); "
                "loading the default weights"
            )
    return cls.from_pretrained(base_model, subfolder=subfolder, torch_dtype=dtype)


def load_models(base_model: str, device: Any, dtype: Any) -> dict[str, Any]:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    models = {
        "tokenizer": CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer"),
        "text_encoder": _from_pretrained(CLIPTextModel, base_model, "text_encoder", dtype),
        "vae": _from_pretrained(AutoencoderKL, base_model, "vae", dtype),
        "unet": _from_pretrained(UNet2DConditionModel, base_model, "unet", dtype),
        "noise_scheduler": DDPMScheduler.from_pretrained(base_model, subfolder="scheduler"),
    }
    if models["unet"].config.in_channels != 9:
        raise ValueError(f"{base_model} is not an inpainting UNet (needs 9 input channels)")
    for name in ("text_encoder", "vae", "unet"):
        models[name].requires_grad_(False)
        models[name].to(device)
    return models


def add_lora(unet: Any, cfg: dict[str, Any], torch: Any) -> list[Any]:
    """Attach LoRA layers; returns the trainable params (kept in fp32 for stable fp16 training)."""
    from peft import LoraConfig

    unet.add_adapter(
        LoraConfig(
            r=int(get(cfg, "lora.rank")),
            lora_alpha=int(get(cfg, "lora.alpha")),
            lora_dropout=float(get(cfg, "lora.dropout")),
            init_lora_weights="gaussian",
            target_modules=list(get(cfg, "lora.target_modules")),
        )
    )
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.to(torch.float32)
    return params


def make_optimizer(params: list[Any], cfg: dict[str, Any], on_cuda: bool, torch: Any) -> Any:
    lr = float(get(cfg, "train.learning_rate"))
    if bool(get(cfg, "train.use_8bit_adam")) and on_cuda:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr)
        except ImportError:
            print("[train_lora] bitsandbytes not installed; falling back to torch AdamW")
    return torch.optim.AdamW(params, lr=lr)


def encode_prompt(models: dict[str, Any], prompt: str, device: Any, torch: Any) -> Any:
    tok = models["tokenizer"](
        [prompt],
        padding="max_length",
        max_length=models["tokenizer"].model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        return models["text_encoder"](tok.input_ids.to(device))[0]


def inpaint_inputs(
    models: dict[str, Any], image: Any, mask: Any, dtype: Any, torch: Any
) -> tuple[Any, Any, Any]:
    """(target latents, latent-size mask, masked-image latents), as the inpaint UNet expects."""
    vae = models["vae"]
    scale = vae.config.scaling_factor
    masked_image = image * (mask < 0.5)
    with torch.no_grad():
        latents = vae.encode(image.to(dtype)).latent_dist.sample() * scale
        masked_latents = vae.encode(masked_image.to(dtype)).latent_dist.sample() * scale
    latent_mask = torch.nn.functional.interpolate(mask, size=latents.shape[-2:], mode="nearest")
    return latents, latent_mask.to(latents.dtype), masked_latents


def diffusion_loss(
    models: dict[str, Any], batch: tuple[Any, Any], text: Any, mask_weight: float, torch: Any
) -> Any:
    """Weighted noise-prediction MSE; pixels inside the defect mask count `mask_weight` times."""
    image, mask = batch
    latents, latent_mask, masked_latents = inpaint_inputs(
        models, image, mask, models["vae"].dtype, torch
    )
    scheduler = models["noise_scheduler"]
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device
    )
    noisy = scheduler.add_noise(latents, noise, timesteps)
    unet_in = torch.cat([noisy, latent_mask, masked_latents], dim=1)
    pred = models["unet"](unet_in, timesteps, encoder_hidden_states=text).sample
    if scheduler.config.prediction_type == "v_prediction":
        target = scheduler.get_velocity(latents, noise, timesteps)
    else:
        target = noise
    weight = 1.0 + (mask_weight - 1.0) * latent_mask
    return (weight * (pred.float() - target.float()) ** 2).mean()


# ----------------------------------------------------------------------------- sampling


def build_pipeline(models: dict[str, Any], base_model: str) -> Any:
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

    pipe = StableDiffusionInpaintPipeline(
        vae=models["vae"],
        text_encoder=models["text_encoder"],
        tokenizer=models["tokenizer"],
        unet=models["unet"],
        scheduler=DPMSolverMultistepScheduler.from_pretrained(base_model, subfolder="scheduler"),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)  # keep logs readable (one line per 25 steps)
    return pipe


def save_sample_grid(
    pipe: Any,
    prompt: str,
    train_crops: list[np.ndarray],
    sampling_inputs: list[tuple[np.ndarray, np.ndarray]],
    settings: RunSettings,
    cfg: dict[str, Any],
    path: Path,
    torch: Any,
) -> None:
    """Row 1: training crops (to spot copying). Then: clean+mask outline, generated result."""
    from PIL import Image

    device = pipe.unet.device
    generator = torch.Generator(device="cpu").manual_seed(int(get(cfg, "sampling.seed")))
    res = int(get(cfg, "resolution"))
    tiles: list[np.ndarray] = list(train_crops[:4])
    tiles += [np.full((res, res, 3), 255, np.uint8)] * (4 - len(tiles))
    autocast = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else _null()
    pipe.unet.eval()
    for clean, mask in sampling_inputs:
        with torch.no_grad(), autocast:
            out = pipe(
                prompt=prompt,
                image=Image.fromarray(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)),
                mask_image=Image.fromarray(mask.astype(np.uint8) * 255),
                height=res,
                width=res,
                num_inference_steps=settings.sample_steps,
                guidance_scale=float(get(cfg, "sampling.guidance_scale")),
                generator=generator,
            ).images[0]
        result = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)
        tiles += [overlay_mask(clean, mask), result]
    pipe.unet.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), make_grid(tiles, cols=4, tile=256))


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def save_adapter(unet: Any, out_dir: Path) -> None:
    from diffusers import StableDiffusionInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    out_dir.mkdir(parents=True, exist_ok=True)
    StableDiffusionInpaintPipeline.save_lora_weights(
        save_directory=str(out_dir),
        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
        safe_serialization=True,
    )


# ----------------------------------------------------------------------------- run


def is_complete(out_dir: Path) -> bool:
    info = out_dir / "run_info.json"
    return info.is_file() and json.loads(info.read_text()).get("complete", False)


def train(
    cfg: dict[str, Any],
    settings: RunSettings,
    pairs: list[tuple[Path, Path]],
    clean_paths: list[Path],
    base_model: str,
) -> dict[str, Any]:
    import torch

    on_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if on_cuda else "cpu")
    use_fp16 = on_cuda and get(cfg, "train.mixed_precision") == "fp16"
    dtype = torch.float16 if use_fp16 else torch.float32
    seed_everything(settings.seed)
    rng = np.random.default_rng(settings.seed)
    params = AugmentParams.from_config(cfg)

    models = load_models(base_model, device, dtype)
    if bool(get(cfg, "train.gradient_checkpointing")):
        models["unet"].enable_gradient_checkpointing()
    lora_params = add_lora(models["unet"], cfg, torch)
    optimizer = make_optimizer(lora_params, cfg, on_cuda, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    prompt = prompt_for(cfg, settings.defect)
    text = encode_prompt(models, prompt, device, torch)
    mask_weight = float(get(cfg, "train.mask_loss_weight"))
    max_norm = float(get(cfg, "train.max_grad_norm"))

    data = [(read_image(i), read_mask(m)) for i, m in pairs]
    sample_rng = np.random.default_rng(int(get(cfg, "sampling.seed")))
    train_crops = [make_training_example(img, msk, sample_rng, params)[0] for img, msk in data]
    sampling_inputs = [
        make_sampling_input(
            read_image(clean_paths[int(sample_rng.integers(len(clean_paths)))]),
            data[i % len(data)][1],
            sample_rng,
            params,
        )
        for i in range(settings.num_samples)
    ]
    pipe = build_pipeline(models, base_model)

    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    models["unet"].train()
    started, losses = time.time(), []
    for step in range(1, settings.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(settings.grad_accum):
            img, msk = data[int(rng.integers(len(data)))]
            ex_img, ex_msk = make_training_example(img, msk, rng, params)
            batch = (
                image_to_tensor(ex_img, torch).to(device),
                mask_to_tensor(ex_msk, torch).to(device),
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                loss = diffusion_loss(models, batch, text, mask_weight, torch) / settings.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm)
        scaler.step(optimizer)
        scaler.update()
        losses.append(step_loss)
        if step % 25 == 0 or step == settings.max_steps:
            recent = float(np.mean(losses[-25:]))
            print(
                f"[train_lora] step {step}/{settings.max_steps} loss={recent:.4f} "
                f"elapsed={(time.time() - started) / 60:.1f} min",
                flush=True,
            )
        if step % settings.sample_every == 0 or step == settings.max_steps:
            tag = f"step_{step:04d}"
            save_adapter(models["unet"], settings.out_dir / "checkpoints" / tag)
            save_sample_grid(
                pipe,
                prompt,
                train_crops,
                sampling_inputs,
                settings,
                cfg,
                settings.out_dir / "samples" / f"{tag}.png",
                torch,
            )
    save_adapter(models["unet"], settings.out_dir / "final")
    return {
        "final_loss": round(float(np.mean(losses[-50:])), 5),
        "train_minutes": round((time.time() - started) / 60, 2),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_cuda else 0.0,
        "device": str(device),
        "prompt": prompt,
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--defect", required=True)
    p.add_argument("--k", required=True, help="3, 5 or all")
    p.add_argument("--seed", type=int, default=None, help="override train.seed")
    p.add_argument("--output-root", type=Path, default=None, help="override paths.output_root")
    p.add_argument("--results-csv", type=Path, default=None, help="override paths.results_csv")
    p.add_argument("--base-model", default=None, help="override base_model (tests use a tiny one)")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--config", default="lora")
    p.add_argument("--data-config", default="data")
    p.add_argument("--force", action="store_true", help="retrain even if already complete")
    p.add_argument("--dry-run", action="store_true", help="2 steps on 4 images")
    return p.parse_args(argv)


def settings_from(args: argparse.Namespace, cfg: dict[str, Any]) -> RunSettings:
    seed = args.seed if args.seed is not None else int(get(cfg, "train.seed"))
    root = args.output_root or Path(get(cfg, "paths.output_root"))
    max_steps = int(get(cfg, "dry_run.max_steps" if args.dry_run else "train.max_steps"))
    section = "dry_run" if args.dry_run else "sampling"
    return RunSettings(
        defect=args.defect,
        k=str(args.k),
        seed=seed,
        max_steps=max_steps,
        grad_accum=1 if args.dry_run else int(get(cfg, "train.gradient_accumulation")),
        sample_every=max_steps if args.dry_run else int(get(cfg, "sampling.every_steps")),
        num_samples=2 if args.dry_run else int(get(cfg, "sampling.num_samples")),
        sample_steps=int(get(cfg, f"{section}.num_inference_steps")),
        out_dir=root / ("dryrun" if args.dry_run else "") / f"k{args.k}" / args.defect,
        dry_run=args.dry_run,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, data_cfg = load_config(args.config), load_config(args.data_config)
    if args.defect not in get(data_cfg, "defect_types"):
        raise SystemExit(f"Unknown defect type {args.defect!r}")
    settings = settings_from(args, cfg)
    category = get(data_cfg, "category")
    run_id = f"{category}-lora-{settings.defect}-k{settings.k}-s{settings.seed}"
    csv_path = args.results_csv or Path(get(cfg, "paths.results_csv"))
    if not args.dry_run and not args.force and is_complete(settings.out_dir):
        print(f"[train_lora] {run_id} already complete in {settings.out_dir}; skipping.")
        return 0

    cat_root = category_root(data_cfg, args.data_root)
    splits = load_splits(args.splits or Path(get(data_cfg, "paths.splits_file")))
    pairs = training_pairs(splits, cat_root, settings.defect, settings.k)
    clean = clean_images(splits, cat_root)
    if args.dry_run:
        clean = clean[: int(get(cfg, "dry_run.num_images"))]
    base_model = args.base_model or str(get(cfg, "base_model"))
    print(
        f"[train_lora] {run_id}: {len(pairs)} real training defects, {settings.max_steps} steps, "
        f"seed={settings.seed}, out={settings.out_dir}"
    )

    stats = train(cfg, settings, pairs, clean, base_model)
    info = {
        "run_id": run_id,
        "category": category,
        "defect": settings.defect,
        "k": settings.k,
        "seed": settings.seed,
        "steps": settings.max_steps,
        "train_images": [str(p.relative_to(cat_root)) for p, _ in pairs],
        "base_model": base_model,
        "lora_rank": int(get(cfg, "lora.rank")),
        "dry_run": args.dry_run,
        "complete": True,
        **stats,
    }
    (settings.out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    if not args.dry_run and not run_exists(csv_path, run_id):
        row = {k: v for k, v in info.items() if k not in ("train_images", "complete")}
        append_result(csv_path, row)
    print(
        f"[train_lora] done {run_id}: loss={stats['final_loss']} "
        f"time={stats['train_minutes']} min peak_gpu={stats['peak_gpu_gb']} GB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
