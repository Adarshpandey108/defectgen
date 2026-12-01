"""DefectGen demo (Hugging Face Space, free CPU).

Tabs: Detect (two detectors side by side), GenAI gallery (precomputed), Results (from the CSVs).
Everything shown is built by `python -m defectgen.demo.build` into ./assets; this file only
displays it and runs the two small segmentation models.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

ASSETS = Path(__file__).parent / "assets"
INFO = json.loads((ASSETS / "info.json").read_text())
GALLERY = json.loads((ASSETS / "gallery.json").read_text())
REPORT = (ASSETS / "results" / "report.md").read_text()
K, N_SYN = INFO["k"], INFO["n_synthetic"]
CONF, IMGSZ = INFO["detect"]["conf"], INFO["detect"]["imgsz"]
MODELS = {name: YOLO(str(ASSETS / "models" / f"{name}.pt")) for name in ("real_only", "genai")}
TITLES = {
    "real_only": f"Trained on {K} real defects per type",
    "genai": f"Same {K} real defects + {N_SYN} GenAI defects per type",
}


def section(title: str) -> str:
    """One '## title' section of the generated report (tables only)."""
    match = re.search(rf"## {re.escape(title)}\n\n(.*?)(?=\n## |\n!\[|\Z)", REPORT, re.S)
    return match.group(1).strip() if match else ""


def headline() -> str:
    match = re.search(r"\*\*Headline:\*\* (.*)", REPORT)
    return match.group(1) if match else ""


def run_model(name: str, rgb: np.ndarray) -> tuple[np.ndarray, str]:
    result = MODELS[name].predict(rgb[..., ::-1], conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    drawn = result.plot()[..., ::-1]  # BGR -> RGB
    found = [
        f"{result.names[int(c)]} ({p:.2f})"
        for c, p in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=True)
    ]
    return drawn, ", ".join(found) if found else "no defect found"


def detect(image: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    if image is None:
        return None, None, "Upload a leather image or click an example."
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    real_img, real_txt = run_model("real_only", image[..., :3])
    gen_img, gen_txt = run_model("genai", image[..., :3])
    text = f"**{TITLES['real_only']}:** {real_txt}\n\n**{TITLES['genai']}:** {gen_txt}"
    return real_img, gen_img, text


def model_note() -> str:
    rows = []
    for name in ("real_only", "genai"):
        m = INFO["models"][name]
        rows.append(
            f"| {TITLES[name]} | seed {m['seed']} | {float(m['val_mask_map50']):.3f} | "
            f"{float(m['test_mask_map50']):.3f} |"
        )
    return (
        "Each model is the seed with the best **validation** score (the test set never picks "
        "anything). Single-model scores vary a lot with only a few test images; the Results tab "
        "has means over 3 seeds.\n\n| Model | Run | Val mask mAP50 | Test mask mAP50 |\n"
        "|---|---|---|---|\n" + "\n".join(rows)
    )


INTRO = f"""
# DefectGen: GenAI synthetic defects for low-data defect detection

A diffusion inpainting model, fine-tuned with LoRA on only a few real defect photos, paints new
defects onto clean leather. Those images (with automatically refined labels) are added to the
training set of a defect segmentation model, and everything is measured on **real images only**.

**Result:** {headline()}

[Code and full method on GitHub]({INFO["links"]["github"]}) ·
[LoRA weights on the Hugging Face Hub]({INFO["links"]["lora"]})
"""

GALLERY_NOTE = """
Each row: **clean leather** (a real training image) · **GenAI defect** painted by the LoRA for
that defect type · **label** (green) computed from the pixels that actually changed.
Rows marked *trained on 3* come from LoRAs that saw only 3 real defects; *trained on all* saw
all 8–10. Weak results (faint folds) are shown as they are.

Live generation is not offered here: one 512 × 512 image takes several minutes on this free CPU.
These examples are taken in order from the accepted samples, not hand-picked.
"""

CREDITS = """
---
Images: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) leather
(Bergmann et al., CVPR 2019), **CC BY-NC-SA 4.0**; generated images and models derived from it
are shared under the same non-commercial licence. Detector: Ultralytics YOLO segmentation
(AGPL-3.0). Generator: Stable Diffusion inpainting + LoRA.
"""


with gr.Blocks(title="DefectGen") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Detect"):
        gr.Markdown(
            "Upload a photo of leather (or click an example from the real test set). Both "
            "detectors run on it. If nothing is outlined, that model found no defect."
        )
        with gr.Row():
            inp = gr.Image(type="numpy", label="Leather image", height=360)
        btn = gr.Button("Detect defects", variant="primary")
        with gr.Row():
            out_real = gr.Image(label=TITLES["real_only"], height=360)
            out_gen = gr.Image(label=TITLES["genai"], height=360)
        found = gr.Markdown()
        gr.Examples(
            examples=[[str(p)] for p in sorted((ASSETS / "examples").glob("*.jpg"))],
            inputs=[inp],
            label="Real test images (never used for training or for any choice)",
        )
        gr.Markdown(model_note())
        btn.click(detect, inputs=[inp], outputs=[out_real, out_gen, found])
        inp.upload(detect, inputs=[inp], outputs=[out_real, out_gen, found])
    with gr.Tab("GenAI gallery"):
        gr.Markdown(GALLERY_NOTE)
        gr.Gallery(
            value=[(str(ASSETS / e["file"]), e["caption"]) for e in GALLERY],
            columns=1,
            height="auto",
            label="clean · GenAI defect · label",
        )
    with gr.Tab("Results"):
        gr.Markdown("### Test mask mAP50, mean ± std over 3 seeds (real test images only)")
        gr.Markdown(section("Test mask mAP50, mean ± std over seeds 0, 1, 2"))
        gr.Image(str(ASSETS / "results" / "plots" / "map_vs_synthetic.png"), show_label=False)
        gr.Image(str(ASSETS / "results" / "plots" / "per_class_ap.png"), show_label=False)
        gr.Markdown("### Per defect class (test AP50)")
        gr.Markdown(section("Test AP50 per defect class (GenAI at its val-chosen amount)"))
        gr.Markdown("### Generation: accept rate and image quality vs held-out real defects")
        gr.Markdown(section("Phase 3: generation and image quality (vs held-out real defects)"))
        gr.Markdown("### 6 × 6 sample grids")
        gr.Gallery(
            value=[
                (str(p), p.stem.replace("_", " · "))
                for p in sorted((ASSETS / "results" / "grids").glob("*.jpg"))
            ],
            columns=3,
            label="GenAI samples per K and defect type",
        )
    gr.Markdown(CREDITS)


if __name__ == "__main__":
    demo.launch()
