# System State & Invariants

This file provides a living snapshot of the thesis research architecture, active components, and non-negotiable invariants.

---

## 1. Research Project Specifications
* **Primary Topic:** Computational Digital Pathology: Multi-Class Tissue Semantic Segmentation on Whole Slide Images (WSIs).
* **Target Dataset:** BCSS (Breast Cancer Semantic Segmentation)
  - 151 patients, 23,422 patches.
  - 5-Class Target: Tumor Epithelium, Stroma, Necrosis, Lymphocytes, Background.
* **Primary Metrics:** Mean Intersection-over-Union (mIoU), Mean Dice Coefficient (mDice), Class-wise Dice.
* **Supervisory Committee:** Dr. Partha Pratim Sarangi, Dr. Deepak Ranjan Nayak (NIT Patna).

---

## 2. Hard Invariants (Must Not Be Broken)
1. **Zero Data Leakage:** Patches must be partitioned strictly by patient ID. Never perform random patch-level splitting.
2. **Deterministic Reproducibility:** Fixed seeds (`torch.manual_seed(42)`, `np.random.seed(42)`). On Colab T4, `cudnn.benchmark=True` is permitted when `cudnn.deterministic=True` triggers 7+ GB workspace OOM fallbacks.
3. **Weight Hygiene:** Never commit model weights (`*.pt`, `*.pth`, `*.onnx`) or gigapixel WSIs to Git.
4. **Epistemic Honesty:** All claims in the thesis manuscript must trace back to recorded experiment numbers in `ITERATIONS.md` or verified citations.
5. **Socratic Guided Learning:** The assistant functions as a tutor/mentor. Do not generate finished code blocks for model architectures, losses, or metrics; provide shape contracts and let the student implement the logic ([DEC-004]).
6. **Multi-Chat State Synchronization:** `.memory/` and `GEMINI.md` serve as the universal shared state across all distinct Antigravity chat threads in this workspace.
7. **Colab / Zen Browser Output Hygiene:** Always disable PyTorch Lightning / TQDM multi-line progress bars in Colab notebooks (`enable_progress_bar=False` / `--no-progress-bar`) and emit one compact flushed summary line per epoch instead, preventing Firefox/Zen browser tab freezes from 5,000+ wrapped progress-bar DOM lines.

---

## 3. Active Learning & Implementation Milestones
* **Stage 01 — U-Net Baseline (`01_supervised_baselines/`):** Completed (`[CYCLE-01]`: Test `mDice = 0.7798`, `mIoU = 0.6464`).
* **Stage 01 — DeepLabV3 (`01_supervised_baselines/models/deeplabv3.py`):** Completed (`[CYCLE-02]`: Test `mDice = 0.7689`, `mIoU = 0.6353`; best on Tumor/Necrosis/Lymphocytes).
* **Stage 01 — ResUNet (`01_supervised_baselines/models/resunet.py`):** Completed (`[CYCLE-03]`: Test `mDice = 0.7644`, `mIoU = 0.6257`; matched U-Net on `Bg/Other = 0.6323`).
* **Stage 01 — TransUNet (`01_supervised_baselines/models/transunet.py`):** Completed (`[CYCLE-04]`: Test `mDice = 0.7748`, `mIoU = 0.6425`; #1 on Tumor `0.8849` & Necrosis `0.8095`).
* **Next Baselines (`01_supervised_baselines/models/`):** `UNet++` and `Swin-UNet`.
* **Stage 01 — Rectification Action Item (Dec 15 Meeting):** Replace bilinear upsampling with `ConvTranspose2d` in U-Net and verify final layer activation / channel outputs.
* **Phase 2 — DFA Paper Reproduction (CRAG Seed-42 Complete — 5/5 Done):** `02_dfa_reproduction/` built, hardened (`9a77bb7`, `f8cc7d5`), and unit-tested (`13/13` passing; Stage 1 `8/8` passing). All 5 `seed=42` runs completed and archived (`outputs/crag_reproduction_summary.csv`): **`crag_base_no_fl`** (`[CYCLE-06]`: Test `0.8875` / Val `0.8628`), **`crag_base_fl`** (`[CYCLE-07]`: Test `0.8750` / Val `0.8588`), **`crag_cffa`** (`[CYCLE-08]`: Test `0.9227` / Val `0.8959`), **`crag_hcfa`** (`[CYCLE-09]`: Test `0.9196` / Val `0.8969`), and **`crag_dfa`** (`[CYCLE-05]`: Test `0.9222` / Val `0.8931`). Next: seeds `123` & `2026`, optional zero-bias `focal_fusion` control, and BCSS sync with Ishuvi (`[DEC-006]`, `[DEC-007]`). Supervisory diff note saved at `02_dfa_reproduction/SUPERVISOR_NOTES_DIFF_VS_PAPER.md`.
* **Stage 02 (`02_wsss_sshr/`):** Pending completion of Stage 01 supervised baselines (`SSHR` + `DFA-Imbalance`).

---

## 4. Directory Layout & Roles
* `01_supervised_baselines/`: Self-contained 1st-meeting fully supervised BCSS baselines in pure PyTorch (`U-Net`, then `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`).
  - `configs/`, `data_prep/`, `datasets/`, `models/`, `losses_metrics/`, `notebooks/`, `outputs/`.
* `02_dfa_reproduction/`: Self-contained Phase 2 exact DFA reproduction suite for CRAG (Colab A100), vendoring `lakmali240/DFA-Imbalance` (`392f7e5`) core modules with fixed data/eval/checkpointing pipeline.
  - `configs/`, `data_prep/`, `datasets/`, `dataset_cfg/`, `network/`, `segment_anything/`, `notebooks/`, `tests/`.
* `02_wsss_sshr/`: Reserved for the main thesis experiment (`SSHR` + `DFA-Imbalance`), completely decoupled from `01_supervised_baselines/`.
* `data/`: Gitignored local scratch/sample storage (`data/raw/`, `data/patches/`). Full dataset lives on Google Drive (`MyDrive/Datasets/BCSS/`) and is unzipped to `/content/data/` in Colab.
* `manuscript/`: Overleaf/LaTeX chapters and reference PDFs (`3170_paper.pdf`, `6050_paper.pdf`).
* `.memory/`: Self-contained decision ledger (audit-ready).
