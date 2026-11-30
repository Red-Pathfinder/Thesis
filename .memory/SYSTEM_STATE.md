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

---

## 3. Active Learning & Implementation Milestones
* **Stage 01 — U-Net Baseline (`01_supervised_baselines/`):** Completed 15-epoch T4 run (`[CYCLE-01]`: Test `mDice = 0.7798`, `mIoU = 0.6464`). Outputs saved locally and on Drive.
* **Stage 01 — DeepLabV3 (`01_supervised_baselines/models/deeplabv3.py`):** Pure PyTorch Dilated ResNet-34 + ASPP implemented & unit-tested; ready for Colab/Kaggle training (`configs/bcss_deeplabv3.yaml`).
* **Next Baselines (`01_supervised_baselines/models/`):** `TransUNet`, `UNet++`, `ResUNet`, and `Swin-UNet`.
* **Stage 02 (`02_wsss_sshr/`):** Pending completion of Stage 01 supervised baselines (`SSHR` + `DFA-Imbalance`).

---

## 4. Directory Layout & Roles
* `01_supervised_baselines/`: Self-contained 1st-meeting fully supervised BCSS baselines in pure PyTorch (`U-Net`, then `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`).
  - `configs/`, `data_prep/`, `datasets/`, `models/`, `losses_metrics/`, `notebooks/`, `outputs/`.
* `02_wsss_sshr/`: Reserved for the main thesis experiment (`SSHR` + `DFA-Imbalance`), completely decoupled from `01_supervised_baselines/`.
* `data/`: Gitignored local scratch/sample storage (`data/raw/`, `data/patches/`). Full dataset lives on Google Drive (`MyDrive/Datasets/BCSS/`) and is unzipped to `/content/data/` in Colab.
* `manuscript/`: Overleaf/LaTeX chapters and reference PDFs (`3170_paper.pdf`, `6050_paper.pdf`).
* `.memory/`: Self-contained decision ledger (audit-ready).
