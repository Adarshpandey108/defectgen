# DefectGen — GenAI Synthetic Defect Generation

**Fine-tuned diffusion inpainting (LoRA) paints realistic industrial defects onto clean product
images, and a leakage-safe experiment measures whether those synthetic images make a defect
segmentation model better when only 3–10 real defect photos exist per class.**

**[Live demo](https://huggingface.co/spaces/adarsh108/defectgen)** (detection runs in your
browser) · **[15 LoRA adapters on the Hugging Face Hub](https://huggingface.co/adarsh108/defectgen-leather-lora)**

<!-- report:headline -->
> **Headline result:** With 5 real defect images per class, adding 100 GenAI synthetic defects per class raised mask mAP50 from 0.653 ± 0.066 to 0.786 ± 0.053 (mean ± std of 3 seeds, real-only test set), on par with copy-paste (0.765 ± 0.015) within seed noise. With 3 real images: 0.600 ± 0.025 → 0.623 ± 0.057, within seed noise; with all real images: 0.742 ± 0.051 → 0.809 ± 0.040, a gain beyond seed noise. Copy-paste stays ahead of GenAI with 3 real and all real images.
<!-- /report:headline -->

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
| Generator | Stable Diffusion inpainting + LoRA (`diffusers`, `peft`), 25-step sampling |
| Detector | YOLO segmentation (Ultralytics) |
| Image quality | KID (`torchmetrics`) + a real-vs-synthetic classifier test |
| Baselines | Real-only and copy-paste augmentation |
| Demo | Static Hugging Face Space; detection runs in the browser (ONNX Runtime Web) |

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

Test mask mAP50 on **real images only**, mean ± std over seeds 0, 1, 2. The GenAI amount
(50, 100 or 200 per type) is chosen on val, never on test; "Both" (GenAI + copy-paste) was run
only for the K where GenAI gained most on val (K = 3), as planned. Every run gets the same
training budget (1600 images per epoch, up to 30 epochs, early stopping on val).

<!-- report:results -->
| Real images per type (K) | Real only | + Copy-paste | + GenAI synthetic (best on val) | + Both |
|---|---|---|---|---|
| 3 | 0.600 ± 0.025 | 0.743 ± 0.035 | 0.623 ± 0.057 (50/type) | 0.743 ± 0.040 (50/type) |
| 5 | 0.653 ± 0.066 | 0.765 ± 0.015 | 0.786 ± 0.053 (100/type) | not run |
| All (8–10) | 0.742 ± 0.051 | 0.923 ± 0.018 | 0.809 ± 0.040 (100/type) | not run |
<!-- /report:results -->

![Test mask mAP50 vs number of GenAI images per type, one line per K](results/plots/map_vs_synthetic.png)

![Test AP50 per defect class: real only, copy-paste, GenAI](results/plots/per_class_ap.png)

**What this means**

- GenAI synthetic defects clearly help when only a few real defects exist, as long as there are
  at least 5 per class: the gain over real-only is larger than the seed spread at K = 5 and
  K = all.
- With 3 real defects per class the generator is too weak (faint folds, speckled cuts) and the
  gain is within noise.
- Simple copy-paste of the same real defects is a strong baseline: GenAI matches it at K = 5,
  and copy-paste stays well ahead when all real defects are used. Mixing both at K = 3 gave no
  extra gain.
- Val has only 3 defects per class, so the val-chosen amount is often not the best on test
  (for example, 200/type was worst on val but best on test at K = all). The rule "choose on
  val" was kept anyway; picking on test would leak.

Full tables (whole grid, per-class AP, accept rates, KID and real-vs-fake accuracy):
[`results/report.md`](results/report.md). Sample grids per type and K: [`results/grids/`](results/grids/).
Regenerate everything from the CSVs with `make report`.

### Defect captions (Phase 7)

Each test image gets a one-line caption such as *"Glue defect, small size, near the top-left.
Severity: low."* (or *"No defect."*). Ground-truth captions are made from the masks: type from
the folder, location on a 3 × 3 grid, size from the area-share tertiles of the K = 5 train
masks. Two captioners are compared, each trained with K = 5 real defects per type, with and
without the 100/type GenAI images: a small open vision-language model fine-tuned to write the
caption, and fixed rules applied to the YOLO segmentation detector's predicted mask. Accuracy
on the 51 real test images, mean ± std over seeds 0, 1, 2:

<!-- report:vlm -->
Adding the GenAI images to the fine-tuned captioner: type 0.90 → 0.93 (better); location 0.47 → 0.78 (better); size 0.53 → 0.71 (better); whole caption 0.58 → 0.77 (better).

| Captioner | Type | Location | Size | Whole caption |
|---|---|---|---|---|
| Fine-tuned VLM, real only | 0.895 ± 0.030 | 0.467 ± 0.033 | 0.533 ± 0.033 | 0.575 ± 0.030 |
| Fine-tuned VLM, + GenAI | 0.935 ± 0.030 | 0.778 ± 0.069 | 0.711 ± 0.051 | 0.771 ± 0.023 |
| Detector masks → rule caption, real only | 0.909 ± 0.011 | 0.789 ± 0.019 | 0.722 ± 0.019 | 0.804 ± 0.000 |
| Detector masks → rule caption, + GenAI | 0.902 ± 0.020 | 0.778 ± 0.019 | 0.733 ± 0.033 | 0.817 ± 0.023 |
<!-- /report:vlm -->

- GenAI images help the fine-tuned VLM a lot, mostly on *where* and *how big*: location
  accuracy goes from 0.47 to 0.78 and whole-caption accuracy from 0.58 to 0.77.
- Rule captions from the detector's mask are just as good (whole caption about 0.80) and need
  no extra model. The VLM is the simpler path when no segmentation model exists; the demo shows
  both.

## Project status

| Phase | Status |
|---|---|
| 0 · Repo setup: config loader, seeding, append-only results CSV | ✅ done |
| 1 · Data, splits, YOLO labels, real-only + copy-paste baselines | ✅ done: 18 runs, equal training budget, see `results/baseline.csv` |
| 2 · Inpainting LoRA per defect type × K | ✅ done: 15 adapters trained (~36 min each, 3.1 GB peak GPU), see `results/lora.csv` |
| 3 · Synthetic generation, label refinement, KID / real-vs-fake | ✅ done: 200 accepted images per type per K (fold pass rate 34% at K=3 → 93% at K=all); `results/quality.csv`, sample grids in `results/grids/` |
| 4 · 36-run detector sweep | ✅ done: 27 GenAI runs + 9 real-only (from Phase 1) + 3 GenAI & copy-paste; choices on val (`results/selection.json`) |
| 5 · Results report | ✅ done: `make report` rebuilds `results/report.md`, plots and the README results from the CSVs |
| 6 · Hugging Face Space demo | ✅ done: [live demo](https://huggingface.co/spaces/adarsh108/defectgen), detection in the browser (ONNX); [LoRAs on the Hub](https://huggingface.co/adarsh108/defectgen-leather-lora) |
| 7 · Bonus: VLM defect captions | ✅ done: 6 fine-tuned VLM runs + 6 detector-caption runs, see `results/vlm.csv`; the demo shows both captions |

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
