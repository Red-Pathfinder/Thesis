# Phase 2 — Exact CRAG Reproduction of Dynamic Focal Attention (DFA)

Self-contained reproduction suite for **Table 1 (CRAG)** of *Learning Class Difficulty via Dynamic Focal Attention for Histopathology Segmentation* (MICCAI 2026, `manuscript/chapters/6050_paper.pdf`), vendoring the core architecture from [`lakmali240/DFA-Imbalance`](https://github.com/lakmali240/DFA-Imbalance) (commit `392f7e5`) while fixing upstream data/evaluation bugs without altering the DFA attention math.

*(BDSA is private per the authors' README; Ishuvi is handling BCSS in parallel. This suite targets CRAG first and keeps `01_supervised_baselines/` and `02_wsss_sshr/` completely decoupled.)*

---

## Paper Table 1 Targets (CRAG, 1536×1536, 60 Epochs, 3 Seeds)

| Config | Method | Paper mDice | Paper mIoU | Non-gland Dice | Gland Dice |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `crag_base_no_fl` | Base w/o FL | `0.8423 ± 0.003` | `0.7276 ± 0.004` | `0.8392` | `0.8454` |
| `crag_base_fl` | Base w/ FL | `0.8520 ± 0.002` | `0.7422 ± 0.003` | `0.8487` | `0.8553` |
| `crag_cffa` | CFFA (Eq. 2) | `0.8707 ± 0.002` | `0.7711 ± 0.003` | `0.8643` | `0.8771` |
| `crag_hcfa` | HCFA (Eq. 3, 2-stage) | `0.8806 ± 0.002` | `0.7868 ± 0.002` | `0.8712` | `0.8901` |
| `crag_dfa` | **DFA (Eq. 4–7)** | **`0.8858 ± 0.002`** | **`0.7951 ± 0.002`** | **`0.8774`** | **`0.8942`** |

### Seed-42 Reproduced Results (`outputs/crag_reproduction_summary.csv`)

| Config | Best Ep. | Val mDice | Test mDice | Test mIoU | Δ mDice vs. Paper | Non-gland Dice | Gland Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `crag_base_no_fl` | Ep 38 | `0.8628` | `0.8875` | `0.7981` | `+0.0452` | `0.9008` | `0.8743` |
| `crag_base_fl` | Ep 24 | `0.8588` | `0.8750` | `0.7780` | `+0.0230` | `0.8880` | `0.8619` |
| `crag_cffa` | Ep 50 | `0.8959` | **`0.9227`** | **`0.8567`** | `+0.0520` | **`0.9349`** | **`0.9104`** |
| `crag_hcfa` | Ep 39 | **`0.8969`** | `0.9196` | `0.8514` | `+0.0390` | `0.9309` | `0.9083` |
| `crag_dfa` | Ep 55 | `0.8931` | `0.9222` | `0.8559` | `+0.0364` | `0.9344` | `0.9099` |

---

## Dataset Contract (`dataset_cfg/CRAG_cv.csv`)
- **Total:** 213 colorectal adenocarcinoma images (20×, resized to `1536×1536`).
- **Splits:** `train = 138` (`fold ∈ {1, 2, 3, 4}`) | `val = 35` (`fold = 0`) | `test = 40` (`fold = -1`).
- **Mask remapping:** Raw binary/instance masks → `{0: Non-gland, 1: Gland}` on disk → shifted `+1` in loader (`0: Ignored, 1: Non-gland, 2: Gland`, `num_classes=3`).
- **Download sources:**
  1. [SAM-Path Public Google Drive](https://drive.google.com/drive/folders/1BUPZz3nB52J5zRs1ZcEvNK03zw18BeLN) *(preprocessed `img/` + `mask/`)*
  2. [Warwick TIA Lab (MILD-Net)](https://warwick.ac.uk/fac/cross_fac/tia/data/mildnet/) *(raw `train/` + `valid/`)*

---

## Quick Start on Google Colab (A100 Recommended)
1. Upload/shortcut CRAG to `MyDrive/Datasets/DFA_Reproduction/CRAG` (folder or `.zip`).
2. Open [`notebooks/Run_CRAG_DFA_Colab.ipynb`](notebooks/Run_CRAG_DFA_Colab.ipynb) in Colab with **A100 GPU** (L4/T4 also auto-supported with `batch_size=2, accum=2`).
3. Run `CONFIG_NAME` in order:
   1. `crag_base_no_fl`
   2. `crag_base_fl` *(produces `val_metrics.json` used by HCFA)*
   3. `crag_cffa`
   4. `crag_hcfa` *(auto-loads Stage 1 `crag_base_fl_seed<SEED>/val_metrics.json`)*
   5. `crag_dfa` *(repeat across seeds `42`, `123`, `2026`)*
4. Extract each `<run_tag>_results_for_github.zip` into `02_dfa_reproduction/outputs/` and run:
   ```bash
   python 02_dfa_reproduction/compare_crag_runs.py
   ```

---

## Documented Upstream Bugs Fixed (DFA Attention Math Unchanged)
*(Full meeting-ready comparison table for supervisors: [`SUPERVISOR_NOTES_DIFF_VS_PAPER.md`](SUPERVISOR_NOTES_DIFF_VS_PAPER.md).)*

1. **Mask corruption fixed:** Upstream `main_save_best.py` hardcoded `BCSSImageMaskDataset` (BDSA grayscale remapper), which wiped CRAG/BCSS integer masks to `0`. Replaced with `CRAGImageMaskDataset`.
2. **Evaluation bug fixed:** Upstream `get_metrics` used `num_classes + 1` (phantom empty class) and `CRAG_DFA.py` set `ignored_classes_metric: 1` (masking out Non-gland). Replaced with exact global confusion-matrix evaluation over classes `{1, 2}`.
3. **Checkpoint & W&B fixes:** Upstream `main_save_best.py` had no `ModelCheckpoint` and required W&B `log_model=True`. Added `ModelCheckpoint(monitor="val/mDice")` + `last.ckpt` auto-resume + offline `CSVLogger`.
4. **Paper Sec. 3.1 alignment:** Default configs use `batch_size=4`, `scheduler="cosine"`, `delta_init_scale=0.8`, `use_prior_in_forward=False`, `lambda=1e-4`, `delta_lr_multiplier=100.0`, and `f_c={1: 0.460, 2: 0.540}`.
5. **PyTorch ≥ 2.6 checkpoint safety:** Added `weights_only=False` fallback in `segment_anything/build_sam.py` and `network/hipt/hipt_prompt.py`.
6. **Optional `jpeg4py`:** Guarded import so PNG workflows don't require `libturbojpeg`.

*Note: Two subtle upstream decoder behaviors are intentionally preserved for exact first-pass reproduction and logged for supervisory review: (a) `FocalAttention` applies `softmax(..., dim=-1)`, so query-side bias (`[1,1,N_q,1]`) cancels and only `image → token` bias (`[1,1,1,N_k]`) is active; (b) bias indices `1:1+C` shift by one relative to `masks[:, 1:, :, :]`.*

---

## Local Verification
```bash
.venv/bin/python -m pytest 02_dfa_reproduction/tests/test_dfa_crag.py -v
```
