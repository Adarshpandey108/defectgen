# DefectGen — GenAI Synthetic Defect Generation

**Fine-tuned diffusion inpainting (LoRA) paints realistic industrial defects onto clean product
images, and a leakage-safe experiment measures whether those synthetic images make a defect
segmentation model better when only 3–10 real defect photos exist per class.**

> **Headline result:** _pending. Filled in from `results/*.csv` after Phase 5, never estimated._
> Target form: "With only 3 real defect images per class, adding GenAI synthetic defects raised
> mask mAP50 from X to Y (mean of 3 seeds, real-only test set)."

## Why

Factories rarely have enough photos of defects: collecting them takes weeks of production.
If a few real examples can be turned into hundreds of realistic, correctly labelled synthetic
ones, inspection models can ship sooner.

## Pipeline

```
Real defect images ─▶ Fine-tune inpainting ─▶ Paint defects onto clean train images
(K = 3, 5, all/type)   (one LoRA per type)              │
                                                         ▼
Test on REAL images ◀─ Train detector ◀──────── Refine labels + reject bad samples
(3 seeds, never synthetic)  (real + synthetic)
```

Each K runs the whole loop separately, so the K = 3 model never sees more than 3 real defects
per type, not even through the LoRA.

| Stage | Tooling |
|---|---|
| Generator | Stable Diffusion inpainting + LoRA (`diffusers`, `peft`), fast sampling with LCM-LoRA |
| Detector | YOLO segmentation (Ultralytics) |
| Image quality | KID (`torchmetrics`) + a real-vs-synthetic classifier test |
| Baselines | Real-only and copy-paste augmentation |
| Demo | Gradio on Hugging Face Spaces |

## How data leakage is prevented

Getting this wrong would make every number meaningless, so the rules are enforced in code and
tests, not just written down:

- **Fixed, committed splits.** Per defect type: 6 test / 3 val / rest train pool (seeded). Clean
  `test/good` images are split across val and test. `data/splits.json` is committed.
- **Nested K subsets.** K = 3 ⊂ K = 5 ⊂ all, drawn only from the train pool
  (`validate_splits` raises `LeakageError` otherwise).
- **Val and test are real images only.** `build_run_samples` refuses any training set that
  contains a val/test image.
- **Synthetic and copy-paste images use only the K train defects** and are painted onto
  `train/good` images. Each synthetic set carries a manifest with its K, and a run with a
  different K is rejected.
- **Model selection uses val only.** Test is evaluated once per run, at the end.
- **Every number is the mean ± std of 3 seeds.** A gain counts only if it exceeds both
  standard deviations.

## Results

Test mask mAP50, mean ± std over seeds 0, 1, 2. The GenAI amount (50, 100 or 200 per type) is chosen on val, never on test; "Both" was run
only for the K where GenAI gained most on val (K = 3), as planned. Full grid: `results/detector.csv`.
Every run sees the same training budget (1600 images per epoch, up to 30 epochs), so a
small real-only set is not trained for fewer steps than a large augmented one.

| Real images per type (K) | Real only | + Copy-paste | + GenAI synthetic (best on val) | + Both |
|---|---|---|---|---|
| 3 | 0.600 ± 0.025 | 0.743 ± 0.035 | 0.623 ± 0.057 (50/type) | 0.743 ± 0.040 (50/type) |
| 5 | 0.653 ± 0.066 | 0.765 ± 0.015 | 0.786 ± 0.053 (100/type) | not run |
| All (8–10) | 0.742 ± 0.051 | 0.923 ± 0.018 | 0.809 ± 0.040 (100/type) | not run |

## Project status

| Phase | Status |
|---|---|
| 0 · Repo setup: config loader, seeding, append-only results CSV | ✅ done |
| 1 · Data, splits, YOLO labels, real-only + copy-paste baselines | ✅ done: 18 runs, equal training budget, see `results/baseline.csv` |
| 2 · Inpainting LoRA per defect type × K | ✅ done: 15 adapters trained (~36 min each, 3.1 GB peak GPU), see `results/lora.csv` |
| 3 · Synthetic generation, label refinement, KID / real-vs-fake | ✅ done: 200 accepted images per type per K (fold pass rate 34% at K=3 → 93% at K=all); `results/quality.csv`, sample grids in `results/grids/` |
| 4 · 36-run detector sweep | ✅ done: 27 GenAI runs + 9 real-only (from Phase 1) + 3 GenAI & copy-paste; choices on val (`results/selection.json`) |
| 5 · Results report | ⬜ |
| 6 · Hugging Face Space demo | ⬜ |
| 7 · Bonus: VLM defect captions | ⬜ |

## Quickstart

```bash
make venv && make setup      # Python ≥ 3.11
make test                    # unit tests (run on a generated fake dataset, no download)
make lint

# Data (MVTec AD asks you to accept its licence on a web form first):
#   https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
python -m defectgen.data.download --archive /path/to/leather.tar.xz
python -m defectgen.data.splits          # writes data/splits.json

# One detector run (GPU recommended; --dry-run = 2 epochs on 4 images per split)
make setup-detect
python -m defectgen.detect.train_eval --method real --k 3 --seed 0 --dry-run
```

Training runs on free GPUs:
- Detector sweep: Google Colab (T4), `notebooks/03_colab_detector_sweep.ipynb`
- LoRA training: Kaggle (2 × T4, two LoRAs in parallel), `notebooks/01_kaggle_lora.ipynb`,
  or Colab, `notebooks/01_colab_lora.ipynb`

## Repo layout

```
configs/        all settings (data, detector, lora, generate); no magic numbers in code
src/defectgen/  data/ (download, splits, masks→YOLO, copy-paste) · detect/ · gen/ · eval/ · vlm/
notebooks/      thin Colab launchers only
results/        append-only CSVs (one row per run_id), plots, sample grids
tests/          pytest, including leakage tests
```

## Dataset and licences

- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann et al., CVPR
  2019) is licensed **CC BY-NC-SA 4.0** (non-commercial). This is a non-commercial portfolio
  project; the dataset is not redistributed here.
- Ultralytics is AGPL-3.0, so this repository is public under AGPL-3.0.
