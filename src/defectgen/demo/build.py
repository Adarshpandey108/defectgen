"""Build the Space's assets from local results (Phase 6). Nothing here trains or generates.

Writes into paths.assets_dir (served as-is by a static Hugging Face Space):
    models/real_only.onnx, models/genai.onnx   detectors for configs/demo.yaml K (best VAL seed
                                               each), exported to ONNX to run in the browser
    examples/*.jpg                             a few real test images to click on
    gallery/*.jpg                              clean | GenAI defect | label, per defect type and K
    results/                                   plots and sample grids
    data.json                                  everything the page shows: picked runs with their
                                               val/test scores, report tables, file lists, and the
                                               Phase 7 captions of the examples (fine-tuned VLM,
                                               best VAL seed each) + the caption rule's parameters

Usage:
    python -m defectgen.demo.build            # or: make demo-assets
    python -m defectgen.demo.build --dry-run  # print the plan, write nothing
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
import tempfile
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


def vlm_val_score(row: dict[str, str]) -> float:
    """Phase 7 selection metric (configs/vlm.yaml select_metric): (type + location) / 2 on val."""
    return (float(row["val_type_acc"]) + float(row["val_loc_acc"])) / 2


def best_vlm_run(rows: list[dict[str, str]], method: str, k: str) -> dict[str, str]:
    """The fine-tuned VLM seed with the best val score for (method, K); ties -> lowest seed."""
    runs = [r for r in rows if r["method"] == method and str(r["k"]) == k and r["val_type_acc"]]
    if not runs:
        raise ValueError(f"no fine-tuned VLM runs for method={method}, K={k}")
    return max(runs, key=lambda r: (vlm_val_score(r), -int(r["seed"])))


def example_name(rel: str) -> str:
    """test/glue/011.png -> glue_011.jpg (the file name the page shows)."""
    return rel.replace("test/", "").replace("/", "_").replace(".png", ".jpg")


def example_truths(predictions: Path, examples: list[str]) -> dict[str, str]:
    """Ground-truth captions of the example images, from a run's test_predictions.jsonl."""
    truth = {}
    for line in predictions.read_text().splitlines():
        rec = json.loads(line)
        truth[rec["image"]] = rec["truth"]
    missing = [rel for rel in examples if rel not in truth]
    if missing:
        raise ValueError(f"examples missing from {predictions}: {missing}")
    return {example_name(rel): truth[rel] for rel in examples}


def caption_info(
    vlm_rows: list[dict[str, str]],
    runs_dir: Path,
    examples: list[str],
    k: str,
    params: Any,
) -> dict[str, Any]:
    """Captions block of data.json: rule parameters, truths, and each picked VLM's captions."""
    picked = {"real_only": best_vlm_run(vlm_rows, "real", k)}
    picked["genai"] = best_vlm_run(vlm_rows, "synthetic", k)
    names = [example_name(rel) for rel in examples]
    vlm = {}
    for name, r in picked.items():
        caps = json.loads((runs_dir / r["run_id"] / "examples.json").read_text())
        missing = [n for n in names if n not in caps]
        if missing:
            raise ValueError(f"{r['run_id']} has no caption for {missing}")
        vlm[name] = {
            "run_id": r["run_id"],
            "seed": r["seed"],
            "val_score": round(vlm_val_score(r), 4),
            "test_exact_acc": r["test_exact_acc"],
            "captions": {n: caps[n] for n in names},
        }
    run_dir = runs_dir / picked["genai"]["run_id"]
    return {
        "rule": {
            "grid": params.grid,
            "size_cuts": list(params.size_cuts),
            "severity": params.severity,
        },
        "truth": example_truths(run_dir / "test_predictions.jsonl", examples),
        "vlm": vlm,
    }


def report_section(report: str, title: str) -> str:
    """Body of one '## title' section of results/report.md, up to the next heading or image."""
    match = re.search(rf"## {re.escape(title)}\n\n(.*?)(?=\n## |\n!\[|\Z)", report, re.S)
    if not match:
        raise ValueError(f"section {title!r} not in report")
    return match.group(1).strip()


def md_table_html(md: str) -> str:
    """A Markdown pipe table -> HTML table (text is escaped)."""
    lines = [ln.strip().strip("|") for ln in md.strip().splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        raise ValueError("not a table")
    rows = [[html.escape(c.strip()) for c in ln.split("|")] for ln in lines]
    head = "".join(f"<th>{c}</th>" for c in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[2:])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def export_onnx(weights: Path, dest: Path, imgsz: int) -> dict[int, str]:
    """Export a YOLO segmentation .pt to ONNX at `dest`; returns its class names."""
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / weights.name
        shutil.copy(weights, local)
        model = YOLO(str(local))
        onnx_path = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(onnx_path, dest)
        return {int(i): str(n) for i, n in model.names.items()}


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
    p.add_argument("--vlm-config", default="vlm")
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
        "detect": {
            "conf": float(get(cfg, "detect.conf")),
            "iou": float(get(cfg, "detect.iou")),
            "imgsz": int(get(cfg, "detect.imgsz")),
        },
        "links": {
            "github": str(get(cfg, "hub.github_url")),
            "lora": f"https://huggingface.co/{get(cfg, 'hub.lora_repo_id')}",
        },
    }
    examples = pick_examples(splits, defects, int(get(cfg, "detect.examples_per_defect")))
    from defectgen.vlm.data import caption_params

    vlm_cfg = load_config(args.vlm_config)
    if str(get(vlm_cfg, "k")) != k:
        raise ValueError(f"configs/vlm.yaml K={get(vlm_cfg, 'k')} but the demo shows K={k}")
    vlm_rows = read_rows(res / Path(get(vlm_cfg, "paths.results_csv")).name)
    captions = caption_info(
        vlm_rows,
        Path(get(cfg, "paths.vlm_runs_dir")),
        examples,
        k,
        caption_params(splits, cat_root, k, vlm_cfg),
    )
    info["captions"] = captions
    syn_root = Path(get(cfg, "paths.synthetic_dir"))
    gallery = build_gallery(syn_root, cat_root, defects, cfg, out, args.dry_run)
    print(json.dumps(info, indent=2))
    print(f"[demo] {len(examples)} examples, {len(gallery)} gallery panels -> {out}")
    if args.dry_run:
        return 0

    imgsz = int(get(cfg, "detect.imgsz"))
    for name, r in runs.items():
        names = export_onnx(
            find_weights(r["run_id"], weight_dirs), out / "models" / f"{name}.onnx", imgsz
        )
    info["classes"] = [names[i] for i in sorted(names)]
    (out / "examples").mkdir(parents=True, exist_ok=True)
    example_files = []
    for rel in examples:
        img = cv2.imread(str(cat_root / rel))
        name = example_name(rel)
        cv2.imwrite(str(out / "examples" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        example_files.append(f"examples/{name}")
    shutil.copytree(res / "plots", out / "results" / "plots", dirs_exist_ok=True)
    shutil.copytree(res / "grids", out / "results" / "grids", dirs_exist_ok=True)
    report = (res / "report.md").read_text()
    head = re.search(r"\*\*Headline:\*\* (.*)", report)
    data = {
        **info,
        "headline": head.group(1) if head else "",
        "tables": {
            key: md_table_html(report_section(report, title))
            for key, title in get(cfg, "report_sections").items()
        },
        "examples": example_files,
        "gallery": gallery,
        "plots": sorted(f"results/plots/{p.name}" for p in (res / "plots").glob("*.png")),
        "grids": sorted(f"results/grids/{p.name}" for p in (res / "grids").glob("*.jpg")),
    }
    (out / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"[demo] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
