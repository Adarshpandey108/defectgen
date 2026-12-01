"""Upload the 15 LoRAs (model repo) and the demo (Space) to the Hugging Face Hub (Phase 6).

Needs a write token: `hf auth login`. Both repos are created if missing and are public.

Usage:
    python -m defectgen.demo.publish --what lora space   # or: make publish
    python -m defectgen.demo.publish --dry-run           # list what would be uploaded
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from defectgen.config import get, load_config
from defectgen.results import read_rows

LORA_FILE = "pytorch_lora_weights.safetensors"
SPACE_IGNORE = ["__pycache__/*", "*.pyc", "assets/models/*.pt", ".DS_Store"]


def lora_files(lora_root: Path) -> list[Path]:
    """Final adapter + run_info of every (K, defect), relative to lora_root."""
    out = []
    for final in sorted(lora_root.glob(f"k*/*/final/{LORA_FILE}")):
        unit = final.parent.parent
        out.append(final.relative_to(lora_root))
        if (unit / "run_info.json").is_file():
            out.append((unit / "run_info.json").relative_to(lora_root))
    return out


def lora_card(rows: list[dict[str, str]], repo_id: str, github_url: str, base_model: str) -> str:
    """Model card (README.md) for the LoRA repo, built from results/lora.csv."""
    table = "\n".join(
        f"| {r['defect']} | {r['k']} | `k{r['k']}/{r['defect']}/final` | {r['steps']} | "
        f"{float(r['final_loss']):.4f} | {float(r['train_minutes']):.0f} |"
        for r in sorted(rows, key=lambda r: (r["k"], r["defect"]))
    )
    return f"""---
license: cc-by-nc-sa-4.0
base_model: {base_model}
library_name: diffusers
pipeline_tag: image-to-image
tags:
- lora
- inpainting
- stable-diffusion
- defect-detection
- synthetic-data
---

# DefectGen leather defect LoRAs

15 LoRA adapters for Stable Diffusion inpainting: one per **leather defect type** (color, cut,
fold, glue, poke) and per **number of real training defects K** (3, 5, all = 8–10). The K = 3
adapter of a type saw only 3 real photos of that defect. They paint new defects into a masked
region of a clean leather image; the synthetic images were used to train a defect segmentation
model in the [DefectGen project]({github_url}), measured on real test images only.

## Use

```python
import torch
from diffusers import StableDiffusionInpaintPipeline

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "{base_model}", torch_dtype=torch.float16
).to("cuda")
pipe.load_lora_weights(
    "{repo_id}", subfolder="k5/glue/final", weight_name="{LORA_FILE}"
)
# image: 512 x 512 crop of clean leather; mask_image: white where the defect should go
out = pipe(
    prompt="a photo of leather with sks glue defect",
    image=image, mask_image=mask_image, num_inference_steps=25, guidance_scale=7.5,
).images[0]
```

Prompt: `a photo of leather with sks <defect> defect`. Training crops were 448–640 px regions
of the 1024 px images resized to 512, with the defect mask dilated by 6 px; use the same scale.

## Adapters

| Defect | K | Subfolder | Steps | Final loss | Train minutes (T4) |
|---|---|---|---|---|---|
{table}

Rank 8, 800 steps, fp16 on one T4 (about 3.1 GB peak). Each folder's `run_info.json` lists the
exact training images.

## Limitations

- Fold adapters are weak, especially at K = 3 (faint patches instead of creases); about two
  thirds of K = 3 fold samples were rejected by the project's auto-filter.
- Cut at K = 3 tends to produce bright speckles instead of thin slits.
- Trained on one product (leather); not meant for other materials.

## Licence

Trained on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) leather images
(Bergmann et al., CVPR 2019), licensed CC BY-NC-SA 4.0, so these adapters are shared under
**CC BY-NC-SA 4.0** (non-commercial). The base model's own licence (CreativeML Open RAIL-M)
also applies.
"""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--what", nargs="+", choices=["lora", "space"], default=["lora", "space"])
    p.add_argument("--config", default="demo")
    p.add_argument("--lora-config", default="lora")
    p.add_argument("--lora-csv", type=Path, default=Path("results/lora.csv"))
    p.add_argument("--dry-run", action="store_true", help="list uploads, send nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, lora_cfg = load_config(args.config), load_config(args.lora_config)
    lora_root = Path(get(cfg, "paths.lora_root"))
    app_dir = Path(get(cfg, "paths.app_dir"))
    lora_id, space_id = str(get(cfg, "hub.lora_repo_id")), str(get(cfg, "hub.space_id"))
    base_model = str(get(lora_cfg, "base_model"))
    files = lora_files(lora_root)
    card = lora_card(read_rows(args.lora_csv), lora_id, str(get(cfg, "hub.github_url")), base_model)
    n_final = sum(f.name == LORA_FILE for f in files)
    print(f"[publish] {lora_id}: {n_final} adapters, {len(files)} files + README.md")
    print(f"[publish] {space_id}: {app_dir}/ (assets: {(app_dir / 'assets').is_dir()})")
    if args.dry_run:
        for f in files:
            print("   ", f)
        return 0
    if "space" in args.what and not (app_dir / "assets" / "data.json").is_file():
        raise SystemExit("app assets missing: run `make demo-assets` first")

    from huggingface_hub import HfApi

    api = HfApi()
    if "lora" in args.what:
        if n_final != 15:
            raise SystemExit(f"expected 15 adapters under {lora_root}, found {n_final}")
        api.create_repo(lora_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            repo_id=lora_id,
            folder_path=lora_root,
            allow_patterns=[str(f) for f in files],
            commit_message="Upload 15 leather defect LoRAs",
        )
        api.upload_file(
            path_or_fileobj=card.encode(),
            path_in_repo="README.md",
            repo_id=lora_id,
            commit_message="Model card",
        )
        print(f"[publish] https://huggingface.co/{lora_id}")
    if "space" in args.what:
        api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=app_dir,
            ignore_patterns=SPACE_IGNORE,
            commit_message="Deploy DefectGen demo",
        )
        print(f"[publish] https://huggingface.co/spaces/{space_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
