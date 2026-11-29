# DefectGen: GenAI Synthetic Defect Generator — Build Spec

Nov 29, 2026 · @ADARSH

## Overview

DefectGen uses a fine-tuned diffusion model to paint realistic defects onto clean product
images, then proves those synthetic images make a defect detector better when real defect
data is scarce.

**The one headline result to aim for:** "With only 10 real defect images per class, adding
GenAI synthetic defects raised detector mask mAP50 from X to Y." Every phase below exists to
produce that sentence honestly.

**Why it matters:** factories rarely have enough defect photos. Collecting them takes weeks of
production. Synthetic data cuts that time.

**In scope**

- One MVTec AD product category first (leather), a second category only if time allows
- Diffusion inpainting fine-tuned with LoRA, one adapter per defect type
- A segmentation detector trained real-only vs real + synthetic, at three data sizes
- Image quality checks (KID score, a real-vs-fake classifier test)
- A Hugging Face Space demo
- Bonus: a small vision-language model that writes a one-line defect description

**Out of scope**

- Real-time camera deployment or hardware
- Any client or company data (use only public datasets)
- Training a diffusion model from scratch

**Time estimate:** about 4 weeks of evenings, or 10–12 full days.

### Pipeline (6 steps)

Synthetic defects are judged only on real test images.

```
Real defect images      ->  Fine-tune inpainting     ->  Paint defects
(K = 3, 5 or all/type)      (one LoRA per defect type)    (onto clean train images)
                                                                |
Test on real images     <-  Train detector           <-  Refine labels
(never synthetic, 3 seeds)  (real + synthetic)            (reject bad samples)
```

Each K value runs this whole loop separately, so the K = 3 model never sees more than 3 real
defects per type.

## How to use this doc with Claude Code

Work one phase at a time: give Claude Code that phase's prompt, check its acceptance criteria
yourself, commit, then move on.

1. Create an empty GitHub repo `defectgen` and clone it.
2. Export this doc as Markdown and save it in the repo as `docs/SPEC.md`.
3. Create `CLAUDE.md` in the repo root with the content below.
4. Open Claude Code in the repo and paste the Phase 0 prompt.
5. Training runs on Colab, not your laptop. Claude Code writes the scripts and a notebook; you
   run the notebook on Colab and paste back the logs or metrics.

**Tip:** after each phase, ask Claude Code: "Review this phase against the acceptance criteria
in docs/SPEC.md and list anything missing."

## Tech stack and free resources

Everything runs on free tiers; the only hard limit is Colab's T4 GPU (16 GB) and session time.

| Part | Choice | Why |
|---|---|---|
| Diffusion base | Stable Diffusion 1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting` on Hugging Face) | Fits a T4 at 512 px; SDXL is too heavy for free training |
| Fine-tuning | LoRA via `diffusers` + `peft`, `accelerate` | Small adapters (a few MB), trains in under an hour per class |
| Fast sampling for demo | LCM-LoRA for SD 1.5 | 4–8 steps instead of 30, so the CPU demo stays usable |
| Detector | Ultralytics YOLO segmentation (nano/small size) | Fast to train and compare |
| Image quality metric | `torchmetrics` KID | Works with few images, unlike FID |
| Bonus VLM | Florence-2-base (`microsoft/Florence-2-base`) | Small enough to fine-tune on a T4 |
| Experiment tracking | CSV files + a Colab-friendly logger (Weights & Biases free tier optional) | Simple and reproducible |
| Demo | Gradio on a Hugging Face Space (free CPU) | Free, public link for your resume |
| Training compute | Google Colab free T4 | Free GPU |
| Code | Python 3.11, PyTorch, pytest, ruff | Standard |

**Licence notes:** MVTec AD is non-commercial (CC BY-NC-SA 4.0), which is fine for a portfolio
project; say so in the README. Ultralytics is AGPL-3.0, so keep the repo public.

## Dataset plan

Start with the MVTec AD **leather** category: 5 defect types (color, cut, fold, glue, poke),
pixel masks for every defect, and about 245 clean training images to paint onto.

**What MVTec AD gives you:** its `train/` folder has only clean images. Defect images (with
masks) are only in `test/`, roughly 17–19 per type for leather. So you build your own splits
from those defect images. Count them exactly in Phase 1.

**Splits (per defect type, fixed seed, saved to `data/splits.json`)**

| Split | Real defect images per type | Used for |
|---|---|---|
| Test | 6 | Final numbers only. Never touched during tuning |
| Val | 3 | Early stopping and picking the best synthetic ratio |
| Train pool | the rest (about 8–10) | The only real defects the model or the LoRA may ever see |

All clean `test/good` images are split the same way and added to val and test, so the detector
also learns what "no defect" looks like.

**Low-data regimes:** from the train pool, take K = 3, 5 and all real images per type. This is
the core of the story: the fewer real images, the bigger the GenAI gain should be.

**Synthetic amounts:** 0, 50, 100 and 200 synthetic images per type, added to each K.

**Leakage rules (most important part of the project)**

- The LoRA for regime K is trained on those same K images only. A LoRA trained on all defects
  would leak test-like information into the K=3 run.
- Synthetic images are painted onto clean images from MVTec's `train/good` folder only.
- Synthetic masks come from the K train masks (randomly rotated, scaled and moved) plus simple
  random blob shapes. Never from val or test masks.
- Val and test contain real images only.

**If the test set feels too small:** switch to or add the VisA dataset, which has many more
defect images with masks across 12 categories. Keep leather as the first working pipeline.

## Repo structure

Keep logic in `src/` and use notebooks only as thin Colab launchers, so everything can be
tested locally.

```
defectgen/
├── CLAUDE.md
├── README.md
├── Makefile
├── pyproject.toml
├── configs/
│   ├── data.yaml          # category, split sizes, seeds
│   ├── lora.yaml          # LoRA rank, steps, lr, prompts per defect type
│   ├── generate.yaml      # images per type, mask augmentation, steps
│   └── detector.yaml      # epochs, image size, model size
├── src/defectgen/
│   ├── data/
│   │   ├── download.py    # fetch + verify MVTec AD
│   │   ├── splits.py      # test/val/train-pool + K subsets
│   │   ├── masks.py       # mask augment + random blob masks
│   │   └── to_yolo.py     # masks -> YOLO polygon labels
│   ├── gen/
│   │   ├── train_lora.py  # inpainting LoRA per defect type
│   │   ├── generate.py    # paint defects onto clean images
│   │   └── blend.py       # optional Poisson blend at mask edge
│   ├── detect/
│   │   └── train_eval.py  # train + evaluate one run, append to CSV
│   ├── eval/
│   │   ├── kid.py         # synthetic image quality
│   │   ├── realfake.py    # real-vs-synthetic classifier test
│   │   └── report.py      # tables + plots from results/*.csv
│   └── vlm/               # bonus: Florence-2 captioning
│       ├── make_captions.py
│       └── finetune.py
├── notebooks/
│   ├── 01_colab_lora.ipynb
│   ├── 02_colab_generate.ipynb
│   └── 03_colab_detector_sweep.ipynb
├── app/                   # Hugging Face Space
│   ├── app.py
│   └── requirements.txt
├── results/               # CSVs, plots, sample grids
└── tests/
```

Large files (dataset, LoRA weights, generated images) stay out of Git. Store them on Google
Drive during Colab runs, and upload final LoRA weights to the Hugging Face Hub.

## Build plan by phase

Build the real-only baseline before any GenAI work, so every later number has something honest
to beat.

### Phase 0 — Project setup (half a day)

- `pyproject.toml`, `Makefile` (setup, test, lint), ruff, pytest, a config loader for
  `configs/*.yaml`
- A `seed_everything()` helper and a `results/` CSV writer that appends rows with a `run_id`

**Done when:** `make test` and `make lint` pass on an empty project.

### Phase 1 — Data and real-only baseline (2 days)

- Download MVTec AD leather, verify file counts, print defect counts per type
- Build test / val / train-pool splits and the K = 3, 5, all subsets; save to `data/splits.json`
- Convert masks to YOLO segmentation polygon labels
- Train the detector on real data only for each K (3 seeds each) and log test mask mAP50 and
  mAP50-95
- Add a second, non-GenAI baseline: **copy-paste augmentation** (cut real train defects out with
  their masks and paste them onto clean images). This answers the interview question "why not
  just copy-paste?"

**Done when:** `results/baseline.csv` has 9 real-only rows and 9 copy-paste rows, and a test
checks that no image appears in two splits.

### Phase 2 — Fine-tune the inpainting model with LoRA (2–3 days)

- One LoRA per defect type per K (5 types × 3 K values = 15 small adapters)
- Training input: a real defect image, its mask, and a prompt like
  `a photo of leather with sks glue defect`
- Settings to start with: rank 8, learning rate 1e-4, 800–1,500 steps, batch size 1 with
  gradient accumulation 4, 512 × 512, fp16, gradient checkpointing, 8-bit Adam
- With only 3 images, use strong augmentation: flips, 90° rotations, random crops around the
  defect
- Save a sample grid every 200 steps to catch overfitting (the defect copied pixel-for-pixel)
  early

**Done when:** one LoRA trains on Colab in under 45 minutes and its sample grid shows new defects
that look real but are not copies of the training images.

### Phase 3 — Generate synthetic defects and check quality (2 days)

- For each defect type and K: pick clean images from `train/good`, make a mask (augmented K
  masks or random blobs), and inpaint with that type's LoRA
- Refine the label: inside the mask, keep only pixels that actually changed (threshold the
  difference from the clean image), so the label matches the painted defect
- Auto-reject bad samples: almost no change inside the mask, or changes leaking outside it
- Quality checks: KID between synthetic and real test defects; a small real-vs-synthetic
  classifier (accuracy near 50% means hard to tell apart); a 6 × 6 sample grid per type for
  the README

**Done when:** 200 accepted images per type per K exist, with labels, and `results/quality.csv`
has KID and real-vs-fake accuracy per type.

### Phase 4 — Detector experiments (2 days)

- Run the full grid: K in {3, 5, all} × synthetic in {0, 50, 100, 200} per type × seeds
  {0, 1, 2} = 36 runs
- Same model size, image size, epochs and early stopping for every run; pick the best synthetic
  amount on val, report it on test
- Also try "synthetic + copy-paste" together for the best K

**Done when:** `results/detector.csv` has all 36 runs and no run used test images for any choice.

### Phase 5 — Results report (1 day)

- `src/defectgen/eval/report.py` builds the results table (mean ± std over 3 seeds) and two
  plots: mAP vs number of synthetic images, one line per K; and per-class AP for real-only vs
  best synthetic
- Write the README results section with the headline sentence and real numbers

**Done when:** `make report` regenerates every table and plot from the CSVs.

### Phase 6 — Hugging Face Space demo (1–2 days)

See the "Demo app" section below.

### Phase 7 — Bonus: defect description with a VLM (2 days)

- Make captions automatically from masks: defect type, relative size (share of image area),
  location (top-left, centre and so on), and a severity rule based on size
- Example caption: "Glue defect, medium size, near the centre. Severity: high." Use relative
  size, not centimetres, because the images have no scale
- Fine-tune Florence-2-base on real + synthetic images with these captions; evaluate on real
  test images by checking type accuracy and location accuracy

**Done when:** type accuracy on real test images is reported in `results/vlm.csv` and the demo
shows the caption.

## Experiment protocol and results table

A result only counts if it is the mean of 3 seeds on the untouched real test set, with every
choice made on val.

**Rules**

1. Main metric: mask mAP50 on the real test set. Also report mask mAP50-95 and per-class AP.
2. Every number = mean ± standard deviation over seeds 0, 1, 2.
3. Choose the best synthetic amount using val only, then report that one setting on test.
4. Same detector settings for every run. Only the training data changes.
5. Call a gain real only if it is bigger than the standard deviations of both runs. Otherwise
   write "no clear gain".
6. Report honestly if synthetic data does not help for some defect type. Explaining why is a
   strong interview answer.

**Results table to fill in** — cells hold test mask mAP50 as mean ± std. The headline sentence
uses the K = 3 row.

| Real images per type (K) | Real only | + Copy-paste | + GenAI synthetic (best on val) | + Both |
|---|---|---|---|---|
| 3 | | | | |
| 5 | | | | |
| All (about 8–10) | | | | |

**Image quality table**

| Defect type | KID (lower is better) | Real-vs-synthetic classifier accuracy (50% is ideal) | Accepted / generated |
|---|---|---|---|
| Color | | | |
| Cut | | | |
| Fold | | | |
| Glue | | | |
| Poke | | | |

## Demo app (Hugging Face Space)

The free Space runs on CPU, so live generation uses LCM-LoRA with few steps and everything else
is precomputed or light.

**Tab 1: Generate a defect**

- Pick a clean leather image (or upload one) and a defect type, then draw a mask or click
  "random mask"
- Runs inpainting with that type's LoRA plus LCM-LoRA at 4–8 steps and 512 × 512
- Shows clean image, mask and result side by side, with the time taken
- Expect roughly 20–60 seconds on free CPU. Show a progress bar and say so on the page

**Tab 2: Detect**

- Upload any leather image; runs the real-only detector and the best real + synthetic detector
  side by side
- Shows both masks so visitors can see the difference

**Tab 3: Results**

- The results table, the mAP-vs-synthetic plot, and sample grids from `results/`

**Tab 4 (bonus): Describe**

- Florence-2 caption for the uploaded image

**Fallback if CPU generation is too slow:** keep Tab 1 as a gallery of precomputed examples with
a "generate on Colab" link.

## Risks and fixes

The two biggest risks are the LoRA memorising its few training images and synthetic data giving
no gain; both have planned fixes.

| Risk | How you notice | Fix |
|---|---|---|
| LoRA copies training defects pixel for pixel | Sample grid shows the same defect shape again and again | Fewer steps, lower rank (4), stronger augmentation, stop at the earlier checkpoint |
| Generated defects look fake (blurry, wrong texture) | KID high, real-vs-fake accuracy above 80% | More steps at generation, lower guidance, Poisson blend at mask edges, filter harder |
| Labels don't match the painted defect | Detector learns noisy outlines; low mAP50-95 | Difference-threshold mask refinement (Phase 3); visually check 20 samples per type |
| No gain from synthetic data | GenAI column not above real-only beyond std | Try fewer synthetic images (too many can hurt), mix with copy-paste, or report the honest result and why |
| Colab disconnects mid-sweep | Runs missing from the CSV | Resume logic: skip runs already in CSV; save checkpoints to Google Drive |
| Out of GPU memory on T4 | CUDA OOM error | Batch size 1, gradient checkpointing, 8-bit Adam, 512 px, `enable_attention_slicing()` |
| Test set too small to trust (about 6 per type) | Large std across seeds | Add VisA categories, or report image-level detection rate too |
| Space too slow on free CPU | Generation over 60 s | Precomputed gallery fallback (Demo section) |

## Resume bullet and README checklist

Fill the X and Y with real test numbers only after Phase 5; never estimate them.

**Resume entry (template)**

> **DefectGen — GenAI Synthetic Defect Generation** | Python, PyTorch, Diffusers, LoRA, YOLO,
> Gradio | Live Demo · GitHub
>
> - Fine-tuned Stable Diffusion inpainting with LoRA to generate realistic industrial defects
>   from as few as 3 real images per class.
> - Raised defect segmentation mask mAP50 from X to Y with only 3 real images per class, beating
>   a copy-paste augmentation baseline (3 seeds, real-only test set).
> - Built a leakage-safe evaluation pipeline (KID, real-vs-synthetic test, 36-run sweep) and
>   deployed a public Hugging Face demo.

**README checklist**

- [ ] One-line pitch and the headline number at the very top
- [ ] A before/after image: clean image, mask, generated defect, detection
- [ ] Results table and the mAP-vs-synthetic plot
- [ ] Sample grid per defect type
- [ ] "How we avoided data leakage" section
- [ ] Honest "What didn't work" section
- [ ] How to reproduce: Colab links for each notebook
- [ ] Links: Space demo, LoRA weights on Hugging Face Hub
- [ ] Dataset credit and licence note (MVTec AD, non-commercial)
- [ ] Short LinkedIn post with the before/after image once it's live
