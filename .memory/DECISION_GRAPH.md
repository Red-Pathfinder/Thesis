# Decision Graph & Session Memory

This document tracks all architectural choices, rejected alternatives, and rationale throughout the thesis research lifecycle.

```mermaid
graph TD
    DEC001["DEC-001: Establish Supervised U-Net Baseline on BCSS"] --> DEC002["DEC-002: Cloud-First Colab Strategy with GitHub Sync"]
    DEC001 --> DEC003["DEC-003: Patient-Stratified Data Lineage Contract"]
    DEC001 --> DEC004["DEC-004: Socratic Guided Learning & 4-Phase Curriculum"]
    DEC001 --> DEC005["DEC-005: Isolated 01_supervised_baselines & Amgad-2019 Test Split"]
    DEC001 --> DEC006["DEC-006: Phase 2 Exact Reproduction of DFA on BCSS, BDSA & CRAG"]
    DEC006 --> DEC007["DEC-007: CRAG-First Reproduction Suite in 02_dfa_reproduction/ (Colab A100)"]
    DEC001 -.-> REJ001["REJECTED: Jumping directly to WSSS/SSHR without fully supervised baseline"]
    DEC002 -.-> REJ002["REJECTED: Purely local GPU training (memory & compute bottleneck)"]
    DEC004 -.-> REJ003["REJECTED: End-to-end AI code generation (zero student mastery)"]
    DEC004 -.-> REJ004["REJECTED: Monolithic single-chat context overload"]
    DEC005 -.-> REJ005["REJECTED: Using BCSS-WSSS (image-level train labels) for supervised training"]
```

---

## Decision Nodes

### [DEC-001] Establish Supervised U-Net Baseline on BCSS Dataset
* **Date:** 2026-11-07
* **Status:** Accepted (Supersedes: None | Depends On: None)
* **Context:** The long-term thesis investigates advanced Weakly Supervised Semantic Segmentation (SSHR) and Dynamic Focal Attention (DFA) on Whole Slide Images. However, during our initial committee review (Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak), we aligned on first establishing a reliable, fully supervised baseline.
* **Decision:** Build and train a standard 5-class U-Net segmentation network on the BCSS (Breast Cancer Semantic Segmentation) dataset using Dice and Cross-Entropy loss.
* **Why This Over Alternatives (Rationale):**
  - Serves as the gold-standard benchmark against which weakly supervised methods will be judged.
  - Builds end-to-end competency in Whole Slide Image patch loading, metric evaluation (mIoU / mDice), and patient-level evaluation.
* **Rejected Alternatives:**
  - *Jumping directly to Single-Stage Hierarchical Rectification (SSHR):* Lacks an empirical control baseline to measure the degradation/gap of weak supervision.
  - *ResNet Backbone for classification:* ResNet alone is strictly a classification network; segmentation requires an encoder-decoder localization head.
* **Consequences / Invariants:** Requires BCSS patches and masks. Evaluation must report per-class Dice, mDice, and mIoU.

---

### [DEC-002] Cloud-First Colab Training Strategy with Local Git Sync
* **Date:** 2026-11-07
* **Status:** Accepted (Supersedes: None | Depends On: DEC-001)
* **Context:** Local training of deep segmentation models on 23,422 pathology patches requires substantial GPU memory and long runtimes.
* **Decision:** 
  - Code development, literature review, decision tracking, and LaTeX drafting occur locally in Antigravity.
  - Heavy model training runs on Google Colab (A100 / T4 GPUs) by cloning the GitHub repository.
  - Training metrics and lightweight logs (`metrics.json`) are committed back to GitHub.
  - Heavy model checkpoints (`*.pt`) are saved to mounted Google Drive storage, never committed directly to Git.
* **Why This Over Alternatives:**
  - Prevents local workstation thermal throttling while leveraging cloud accelerator compute.
  - Keeps git repository size lightweight (< 50 MB) while maintaining complete reproducibility.
* **Rejected Alternatives:**
  - *Committing heavy checkpoints directly to Git:* Causes repo bloat and exceeds GitHub file size limits (100 MB).

---

### [DEC-003] Patient-Stratified Data Lineage Contract
* **Date:** 2026-11-07
* **Status:** Accepted (Supersedes: None | Depends On: DEC-001)
* **Context:** In digital pathology, patches from the same patient or Whole Slide Image (WSI) share correlated tissue features and staining artifacts.
* **Decision:** Enforce strict patient-level splitting: all patches from a given patient ID must exist exclusively in either train, validation, or test set.
* **Invariants:** Zero patch leakage across splits. Splitting must be pre-computed and recorded as an immutable manifest (`patch_manifest.csv`).

---

### [DEC-004] Pedagogical Implementation Strategy: Socratic Guided Learning & Multi-Chat Memory
* **Date:** 2026-11-09
* **Status:** Accepted (Supersedes: None | Depends On: DEC-001)
* **Context:** Pragyan decided to fundamentally transform his learning methodology for the Master's thesis and future European PhD applications. In past work, delegating full code implementation to AI prevented the development of tactile coding fluency, debugging intuition, and deep PyTorch comprehension. Furthermore, keeping all conversations (literature, coding, debugging, decisions) in a single chat exhausts the context window.
* **Decision:**
  - **Strict Guided Learning Protocol:** The assistant acts as an adversarial research tutor and mentor, not an autonomous code generator. It must provide mathematical intuition, docstrings, and tensor shape contracts `(B, C, H, W)`, while Pragyan writes the actual logic.
  - **4-Phase Implementation Curriculum:**
    1. *Phase 1:* PyTorch Tensor Fluency, channels-first `(B, C, H, W)`, `nn.Module` subclassing, and the explicit 5-line training loop.
    2. *Phase 2:* U-Net from scratch (`DoubleConv`, `Down`, `Up`, `1x1 Conv` segmentation head).
    3. *Phase 3:* Multiclass Loss Functions (Cross-Entropy + Soft Dice) and Vectorized Evaluation Metrics (Confusion Matrix, per-class IoU, mDice).
    4. *Phase 4:* BCSS Digital Pathology Data Pipeline (H&E stain augmentations, patient-isolated DataLoader, Colab training harness).
  - **Multi-Chat Context Continuity via `.memory/`:** Separate chats will be used for specific tasks (e.g., coding/tutoring, debugging, literature analysis). All chats in this workspace share state seamlessly by reading `.memory/` and the workspace `GEMINI.md` rules.
* **Why This Over Alternatives (Rationale):**
  - Building code by hand develops genuine engineering autonomy and deep diagnostic capabilities necessary for thesis defense and doctoral research.
  - Segregating chats avoids context dilution and model amnesia, while `.memory/` ensures zero loss of project decisions and invariants across sessions.
* **Rejected Alternatives:**
  - *End-to-End AI Code Generation*: Creates an illusion of understanding without technical autonomy; catastrophic for PhD interviews and viva voce defenses.
  - *Monolithic Single-Chat Thread*: Causes rapid token bloat, slowing down response times and degrading reasoning quality.
* **Consequences / Invariants:**
  - All AI responses in this workspace must provide scaffolded hints and shape contracts, requiring Pragyan to implement the core logic.
  - Every significant decision or curriculum milestone must be logged in `.memory/` so new chats remain aligned.

---

### [DEC-005] Isolated `01_supervised_baselines/` & Official Amgad-2019 Patient Split
* **Date:** 2026-11-28
* **Status:** Accepted (Supersedes: None | Depends On: DEC-001, DEC-003)
* **Context:** The first supervisory meeting requires establishing fully supervised 5-class segmentation baselines (`U-Net`, followed by `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`) purely in PyTorch before moving to the primary thesis experiments (`SSHR` + `DFA-Imbalance`). Meanwhile, `BCSS-WSSS` (23,422 train patches) only contains image-level labels in its training split.
* **Decision:**
  - Isolate all Stage 1 supervised experiments under `01_supervised_baselines/` (completely decoupled from future `02_wsss_sshr/`).
  - Source pixel-level masks from `PathologyDataScience/BCSS` (151 0.25 MPP ROIs hosted via Drive shortcut `MyDrive/Datasets/BCSS/`).
  - Map raw BCSS annotations into 5 target classes (`0: Background/Other`, `1: Tumor`, `2: Stroma`, `3: Lymphocytes`, `4: Necrosis`, `255: ignore_index` for `outside_roi`/`exclude`/`undetermined`).
  - Enforce the official Amgad et al. (2019) held-out hospital TSS test split (`OL, LL, E2, EW, GM, S3`) and an 80/20 patient-stratified train/val split.
  - Defer interactive guided explanations until requested by Pragyan while keeping clean documented pure-PyTorch implementations.
* **Rejected Alternatives:**
  - *Training fully supervised U-Net on BCSS-WSSS train split:* Lacks pixel-level masks for training patches.
  - *Mixing Stage 1 baseline scripts into root `src/`:* Creates path coupling before `02_wsss_sshr/`.

---

### [DEC-006] Phase 2: Deep Comprehension & Exact Reproduction of DFA (SAM-Path + Dynamic Focal Attention)
* **Date:** 2026-12-28
* **Status:** Accepted (Supersedes: None | Depends On: DEC-001, DEC-005)
* **Context:** Following the 2026-12-15 supervisory meeting (Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak; notes saved in `Meeting Notes/Meeting_Notes_2026-12-15.webloc`), the committee reviewed Stage 1 baselines alongside the Dynamic Focal Attention (DFA) paper (`manuscript/chapters/6050_paper.pdf`; official repository `https://github.com/lakmali240/DFA-Imbalance`). They aligned on reproducing the paper's exact architecture and experimental setup across all three benchmarks before introducing modifications.
* **Decision:**
  - Deeply study every architectural, mathematical, and implementation nuance of DFA (`SAM-Path` decoder, class-wise softmax attention bias, CFFA/HCFA/DFA progression, warm-start centered log-frequency prior, self-gating gradient, and loss weighting).
  - Reproduce all five configurations (`Base w/o FL`, `Base w/ FL`, `CFFA`, `HCFA`, `DFA`) on `BCSS`, `BDSA`, and `CRAG`, matching the base paper's exact architecture, resolution, epochs, learning rate, and optimizer.
  - Track two additional Dec 15 meeting action items: (1) rectify the Stage 1 U-Net implementation (`ConvTranspose2d` instead of bilinear upsampling, plus verifying final layer activation and channel outputs), and (2) inspect SAM-Path's feature dimension reduction module (`R`) after concatenation to verify feature retention.
* **Why This Over Alternatives (Rationale):**
  - Exact reproduction establishes a verified empirical baseline on `BCSS`, `BDSA`, and `CRAG` and ensures deep comprehension of the codebase before attempting boundary-refinement or false-positive reductions.
* **Rejected Alternatives:**
  - *Modifying DFA or combining it with SSHR before baseline reproduction:* Risks confounding architectural bugs with proposed improvements and breaks apples-to-apples comparison against Table 1 of `6050_paper.pdf`.
* **Consequences / Invariants:**
  - Reproduction runs must match the paper's dataset splits (official train/test + 20% train holdout for validation), resolutions (`1024²` BCSS/BDSA, `1536²` CRAG), epochs (`30/20/60`), `AdamW` (`η=1e-4`, `η_b=1e-2`, cosine annealing), and batch size `4`.

---

### [DEC-007] Phase 2 CRAG-First Exact Reproduction Suite (`02_dfa_reproduction/`, Colab A100)
* **Date:** 2026-12-30
* **Status:** Accepted (Supersedes: None | Depends On: DEC-006)
* **Context:** Inspection of `lakmali240/DFA-Imbalance` (`392f7e5`) revealed that BDSA is private (not distributed due to DUAs/MTAs), while Ishuvi is running BCSS in parallel. Meanwhile, the upstream repo contained critical pipeline bugs (`BCSSImageMaskDataset` wiping CRAG integer masks, no `ModelCheckpoint`, phantom `num_classes+1` metric class, `ignored_classes_metric: 1` masking out Non-gland) and config discrepancies relative to Paper Sec. 3.1.
* **Decision:**
  - Defer BDSA and build a self-contained CRAG reproduction suite under `02_dfa_reproduction/` targeting Google Colab A100 (`batch_size=4, accum=1`, auto-falling back to `2×2` on L4/T4).
  - Vendor exact upstream `segment_anything/`, `network/`, `losses.py`, and `dataset_cfg/CRAG_cv.csv` (preserving the exact DFA decoder mechanics for faithful first-pass reproduction), while fixing data loading (`CRAGImageMaskDataset`), checkpointing (`ModelCheckpoint` + `last.ckpt`), offline CSV logging, PyTorch ≥ 2.6 `weights_only=False` loading, and exact `{1: Non-gland, 2: Gland}` confusion-matrix evaluation.
  - Align all 5 configs (`crag_base_no_fl`, `crag_base_fl`, `crag_cffa`, `crag_hcfa`, `crag_dfa`) strictly to Paper Sec. 3.1 (`1536²`, 60 epochs, `cosine`, `gamma=2.0`, `delta_init_scale=0.8`, `use_prior_in_forward=False`, `lambda=1e-4`, `delta_lr_multiplier=100.0`).
* **Rejected Alternatives:**
  - *Starting with BDSA:* Dataset is private and unavailable for direct download.
  - *Running upstream `main_save_best.py` verbatim:* Silently destroys CRAG masks and omits best-checkpoint saving.
