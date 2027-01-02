# Iterations & Experiment Run Log

Tracks every experimental benchmark cycle, hyperparameter variation, and outcome.

---

## Log Template

| Cycle | Date | Target / Hypothesis | Configuration | Metric Result (mDice / mIoU) | Status | Notes |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **00** | 2026-11-07 | Environment setup & pipeline verification | `baseline_unet_bcss.yaml` | Pending | [INITIALIZED] | Workspace and decision ledger configured. |
| **01** | 2026-11-29 | 5-Class Supervised U-Net Baseline on BCSS (Colab T4) | `bcss_unet.yaml` (15 epochs, bs=4x4, CE+SoftDice) | `0.7798` / `0.6464` (Test) | [COMPLETED] | Best Val mDice `0.7849` at epoch 14; zero leakage across 151 patients. |
| **02** | 2026-11-30 | 5-Class Supervised DeepLabV3 Baseline on BCSS (Colab T4) | `bcss_deeplabv3.yaml` (15 epochs, OS=16, bs=4x4) | `0.7689` / `0.6353` (Test) | [COMPLETED] | Best Val mDice `0.7989` (Ep 15); beat U-Net on Tumor/Necrosis/Lymphocytes, lagged on Bg/Other (`0.5766`). |
| **03** | 2026-12-04 | 5-Class Supervised ResUNet Baseline on BCSS (Colab L4) | `bcss_resunet.yaml` (15 epochs, bs=4x4, dropout=0.1) | `0.7644` / `0.6257` (Test) | [COMPLETED] | Best Val mDice `0.7742` (Ep 15); matched U-Net on Bg/Other (`0.6323`), tight generalization (`-0.0098` gap). |
| **04** | 2026-12-05 | 5-Class Supervised TransUNet Baseline on BCSS (Colab->Kaggle T4) | `bcss_transunet.yaml` (15 epochs, bs=4x4, warmup=1, clip=1.0) | `0.7748` / `0.6425` (Test) | [COMPLETED] | Best Val mDice `0.7846` (Ep 15); #1 on Tumor (`0.8849`) & Necrosis (`0.8095`). |
| **05** | 2026-12-31 | Phase 2 CRAG Exact DFA Reproduction (Colab A100-80GB, seed=42) | `crag_dfa.py` (60 epochs, 1536², bs=4, cosine, γ=2.0, β=0.8) | `0.9222` / `0.8559` (Test) | [COMPLETED] | Val mDice `0.8931` (Ep 55); +3.64% vs Paper `0.8858`; `delta_0` drifted to `-0.1169`. |
| **06** | 2026-12-31 | Phase 2 CRAG Base w/o FL Baseline (Colab L4, seed=42) | `crag_base_no_fl.py` (60 epochs, 1536², bs=2x2, cosine, Dice only) | `0.8875` / `0.7981` (Test) | [COMPLETED] | Val mDice `0.8628` (Ep 38); +4.52% vs Paper `0.8423`; DFA gains `+0.0347` Test mDice. |
| **07** | 2026-12-31 | Phase 2 CRAG Base w/ FL Baseline (Colab L4, seed=42) | `crag_base_fl.py` (60 epochs, 1536², bs=2x2, cosine, α=0.125) | `0.8750` / `0.7780` (Test) | [COMPLETED] | Val mDice `0.8588` (Ep 24); +2.30% vs Paper `0.8520`; unlocks `crag_hcfa`. |
| **08** | 2027-01-01 | Phase 2 CRAG CFFA Baseline (Colab L4, seed=42) | `crag_cffa.py` (60 epochs, 1536², bs=2x2, cosine, fixed γ=2.0) | `0.9227` / `0.8567` (Test) | [COMPLETED] | Val mDice `0.8959` (Ep 50); +5.20% vs Paper `0.8707`; tied with DFA on seed 42. |
| **09** | 2027-01-02 | Phase 2 CRAG HCFA Baseline (Colab L4, seed=42, 2-stage) | `crag_hcfa.py` (60 epochs, 1536², bs=2x2, cosine, fixed p=(0.4948,0.5052)) | `0.9196` / `0.8514` (Test) | [COMPLETED] | Best Val mDice `0.8969` (Ep 39); +3.90% vs Paper `0.8806`; completes all 5 seed-42 methods. |

---

## Detailed Run Notes

### [CYCLE-00]: Environment & Scaffold Verification
* **Objective:** Verify repository structure, Colab runner, dataset loading interfaces, and decision ledger export.
* **Commit:** Initial commit.
* **Outcome:** Workspace ready for baseline U-Net implementation.

### [CYCLE-01]: Pure PyTorch 5-Class U-Net Baseline (`01_supervised_baselines/`)
* **Split:** 85 train patients (5,205 patches) / 21 val patients (1,067 patches) / 45 held-out hospital test patients (2,225 patches; Amgad-2019 TSS codes `OL, LL, E2, EW, GM, S3`).
* **Validation Peak:** Epoch 14 — `Val Loss: 0.5735`, `Val mIoU: 0.6508`, `Val mDice: 0.7849`.
* **Held-Out Test Metrics (`unet_test_metrics.json`):**
  - Overall: `mDice = 0.7798`, `mIoU = 0.6464` (Loss `0.5411`: CE `0.4715`, Dice `0.6107`)
  - `Tumor`: Dice `0.8823`, IoU `0.7894`
  - `Stroma`: Dice `0.8277`, IoU `0.7061`
  - `Necrosis`: Dice `0.7836`, IoU `0.6442`
  - `Lymphocytes`: Dice `0.7725`, IoU `0.6293`
  - `Background/Other`: Dice `0.6328`, IoU `0.4629`
* **Artifacts:** `01_supervised_baselines/outputs/unet_bcss/{unet_history.csv, unet_test_metrics.json, unet_test_predictions.png}`; checkpoint `unet_best.pt` saved on Drive (`MyDrive/Datasets/BCSS/checkpoints/unet_bcss/`).

### [CYCLE-02]: Pure PyTorch 5-Class DeepLabV3 Baseline (`01_supervised_baselines/`)
* **Split:** Identical canonical split (85 train / 21 val / 45 test patients; 5,205 / 1,067 / 2,225 patches).
* **Validation Peak:** Epoch 15 — `Val Loss: 0.5438`, `Val mIoU: 0.6740`, `Val mDice: 0.7989`.
* **Held-Out Test Metrics (`deeplabv3_test_metrics.json`):**
  - Overall: `mDice = 0.7689`, `mIoU = 0.6353` (Loss `0.5249`: CE `0.4513`, Dice `0.5986`)
  - `Tumor`: Dice `0.8846`, IoU `0.7931`
  - `Stroma`: Dice `0.8222`, IoU `0.6980`
  - `Necrosis`: Dice `0.7885`, IoU `0.6508`
  - `Lymphocytes`: Dice `0.7728`, IoU `0.6297`
  - `Background/Other`: Dice `0.5766`, IoU `0.4050`
* **Key Insight:** ASPP multi-scale context outperformed U-Net on `Tumor`, `Necrosis`, and `Lymphocytes`, while `16x` direct upsampling without skip connections caused smoother boundaries and lower `Background/Other` IoU.
* **Artifacts:** `01_supervised_baselines/outputs/deeplabv3_bcss/{deeplabv3_history.csv, deeplabv3_test_metrics.json, deeplabv3_test_predictions.png}`; checkpoint saved on Drive (`MyDrive/Datasets/BCSS_Runs/checkpoints/deeplabv3_bcss/`).

### [CYCLE-03]: Pure PyTorch 5-Class ResUNet Baseline (`01_supervised_baselines/`)
* **Split:** Identical canonical split (85 train / 21 val / 45 test patients; 5,205 / 1,067 / 2,225 patches).
* **Validation Peak:** Epoch 15 — `Val Loss: 0.5760`, `Val mIoU: 0.6369`, `Val mDice: 0.7742`.
* **Held-Out Test Metrics (`resunet_test_metrics.json`):**
  - Overall: `mDice = 0.7644`, `mIoU = 0.6257` (Loss `0.5424`: CE `0.4843`, Dice `0.6005`)
  - `Tumor`: Dice `0.8758`, IoU `0.7790`
  - `Stroma`: Dice `0.8178`, IoU `0.6917`
  - `Necrosis`: Dice `0.7372`, IoU `0.5837`
  - `Lymphocytes`: Dice `0.7591`, IoU `0.6117`
  - `Background/Other`: Dice `0.6323`, IoU `0.4623`
* **Key Insight:** Full encoder-decoder skip connections matched U-Net on `Background/Other` (`0.6323` vs `0.6328`, beating DeepLabV3's `0.5766`) with minimal val-to-test gap (`-0.0098`), while `dropout=0.1` + 15-epoch budget slightly slowed `Necrosis` convergence (`0.7372`, peaking at final epoch 15).
* **Artifacts:** `01_supervised_baselines/outputs/resunet_bcss/{resunet_history.csv, resunet_test_metrics.json, resunet_test_predictions.png}`; checkpoints saved on Drive (`MyDrive/Datasets/BCSS_Model_Runs/checkpoints/resunet_bcss/`).

### [CYCLE-04]: Pure PyTorch 5-Class TransUNet Baseline (`01_supervised_baselines/`)
* **Split:** Identical canonical split (85 train / 21 val / 45 test patients; 5,205 / 1,067 / 2,225 patches).
* **Execution:** Epochs 1–13 on Colab T4, resumed seamlessly at Epoch 14–15 on Kaggle T4.
* **Validation Peak:** Epoch 15 — `Val Loss: 0.5568`, `Val mIoU: 0.6522`, `Val mDice: 0.7846`.
* **Held-Out Test Metrics (`transunet_test_metrics.json`):**
  - Overall: `mDice = 0.7748`, `mIoU = 0.6425` (Loss `0.5270`: CE `0.4567`, Dice `0.5973`)
  - `Tumor`: Dice `0.8849`, IoU `0.7935` (#1 overall)
  - `Stroma`: Dice `0.8223`, IoU `0.6982`
  - `Necrosis`: Dice `0.8095`, IoU `0.6800` (#1 overall, +2.1% over DeepLabV3)
  - `Lymphocytes`: Dice `0.7675`, IoU `0.6227`
  - `Background/Other`: Dice `0.5897`, IoU `0.4182`
* **Artifacts:** `01_supervised_baselines/outputs/transunet_bcss/{transunet_history.csv, transunet_test_metrics.json, transunet_test_predictions.png}`.

### [CYCLE-05]: Phase 2 CRAG Exact DFA Reproduction — `crag_dfa` (Seed 42)
* **Split:** 138 train / 35 val / 40 test (`CRAG_cv.csv`, 213 total); empirical train pixel frequencies `Non-gland 0.5379` / `Gland 0.4621` (Paper Fig. 2 printed swapped `0.460` / `0.540`).
* **Execution:** Colab `NVIDIA A100-SXM4-80GB`, peak VRAM `10.39 GB`, `batch_size=4, accum=1`, 60 epochs, `cosine` LR, `γ=2.0`, `β=0.8`, `use_prior_in_forward=False`, `λ=1e-4`, `η_b=1e-2`.
* **Validation Peak (Epoch 55, `best-ep54-mdice0.8931.ckpt`):** `Val mDice = 0.8931`, `Val mIoU = 0.8068` (`Non-gland 0.8857`, `Gland 0.9004`).
* **Held-Out Test Metrics (`test_metrics.json`):**
  - Overall: `mDice = 0.9222` (`+0.0364` vs Paper Table 1 `0.8858`), `mIoU = 0.8559` (`+0.0608` vs Paper `0.7951`).
  - `Non-gland`: Dice `0.9344`, IoU `0.8770`, Precision `0.9403`, Recall `0.9287`.
  - `Gland`: Dice `0.9099`, IoU `0.8348`, Precision `0.9023`, Recall `0.9177`.
* **Learned Attention Biases (`delta_c`):** `[-0.1169, -0.1526, -0.1321]` — class `0` (`Ignored`) drifted from `0.0` to `-0.1169`, empirically confirming the upstream off-by-one token index shift inside `FocalAttention`.
* **Artifacts:** `02_dfa_reproduction/outputs/crag_dfa_seed42/{test_metrics.json, val_metrics.json, history.csv, bias_history.csv, resolved_config.json, test_predictions.png, bias_trajectory.png}`; checkpoints saved on Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/crag_dfa_seed42/`).

### [CYCLE-06]: Phase 2 CRAG Base w/o FL Baseline — `crag_base_no_fl` (Seed 42)
* **Split:** Identical `CRAG_cv.csv` split (138 train / 35 val / 40 test).
* **Execution:** Colab `NVIDIA L4` (22.0 GB), `batch_size=2, accum=2` (eff_bs=4), 60 epochs (~92 min, ~1.5 min/epoch), `cosine` LR, Dice only (`focal_cof=0.0, dice_cof=1.0, iou_cof=0.0`).
* **Validation Peak (Epoch 38, `best-ep37-mdice0.8628.ckpt`):** `Val mDice = 0.8628`, `Val mIoU = 0.7588` (`Non-gland 0.8523`, `Gland 0.8732`).
* **Held-Out Test Metrics (`test_metrics.json`):**
  - Overall: `mDice = 0.8875` (`+0.0452` vs Paper Table 1 `0.8423`), `mIoU = 0.7981` (`+0.0705` vs Paper `0.7276`).
  - `Non-gland`: Dice `0.9008`, IoU `0.8195`, Precision `0.9402`, Recall `0.8645`.
  - `Gland`: Dice `0.8743`, IoU `0.7767`, Precision `0.8302`, Recall `0.9233`.
* **Key Insight:** Zen/Firefox tab froze on wrapped progress-bar output (~5,000+ DOM lines) while the L4 backend completed all 60 epochs cleanly. Fixed permanently via `--no-progress-bar` and 1-line flushed epoch summaries (`QUIET_PROGRESS=True` default in notebook).
* **Artifacts:** `02_dfa_reproduction/outputs/crag_base_no_fl_seed42/{test_metrics.json, val_metrics.json, history.csv, resolved_config.json, test_predictions.png}`; checkpoints saved on Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/crag_base_no_fl_seed42/`).

### [CYCLE-07]: Phase 2 CRAG Base w/ FL Baseline — `crag_base_fl` (Seed 42)
* **Split:** Identical `CRAG_cv.csv` split (138 train / 35 val / 40 test).
* **Execution:** Colab `NVIDIA L4` (22.0 GB), `batch_size=2, accum=2` (eff_bs=4), 60 epochs (~93 min), `cosine` LR, `focal_cof=0.125, dice_cof=0.875, iou_cof=0.0`, `QUIET_PROGRESS=True` (`--no-progress-bar`).
* **Validation Peak (Epoch 24, `best-ep23-mdice0.8588.ckpt`):** `Val mDice = 0.8588`, `Val mIoU = 0.7527` (`Non-gland 0.8469`, `Gland 0.8706`).
* **Held-Out Test Metrics (`test_metrics.json`):**
  - Overall: `mDice = 0.8750` (`+0.0230` vs Paper Table 1 `0.8520`), `mIoU = 0.7780` (`+0.0358` vs Paper `0.7422`).
  - `Non-gland`: Dice `0.8880`, IoU `0.7986`, Precision `0.9393`, Recall `0.8420`.
  - `Gland`: Dice `0.8619`, IoU `0.7573`, Precision `0.8076`, Recall `0.9241`.
* **Key Insight:** Single-seed focal loss alone (`0.8750` Test / `0.8588` Val) lagged `Base w/o FL` (`0.8875` / `0.8628`), empirically reinforcing the paper's claim that focal loss alone is insufficient/noisy; `DFA` (`0.9222`) beats `Base w/ FL` by **`+0.0472` Test mDice**. Saves `val_metrics.json` required for Stage 2 `crag_hcfa`.
* **Artifacts:** `02_dfa_reproduction/outputs/crag_base_fl_seed42/{test_metrics.json, val_metrics.json, history.csv, resolved_config.json, test_predictions.png}`; checkpoints saved on Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/crag_base_fl_seed42/`).

### [CYCLE-08]: Phase 2 CRAG CFFA Baseline — `crag_cffa` (Seed 42)
* **Split:** Identical `CRAG_cv.csv` split (138 train / 35 val / 40 test).
* **Execution:** Colab `NVIDIA L4` (22.0 GB), `batch_size=2, accum=2` (eff_bs=4), 60 epochs (~90 min), `cosine` LR, fixed CFFA bias `[0.0, -1.2324, -1.5531]`, `focal_cof=0.125, dice_cof=0.875, iou_cof=0.0`, `QUIET_PROGRESS=True`.
* **Validation Peak (Epoch 50):** `Val mDice = 0.8959`, `Val mIoU = 0.8115` (`Non-gland 0.8883`, `Gland 0.9035`).
* **Held-Out Test Metrics (`test_metrics.json`):**
  - Overall: `mDice = 0.9227` (`+0.0520` vs Paper Table 1 `0.8707`), `mIoU = 0.8567` (`+0.0856` vs Paper `0.7711`).
  - `Non-gland`: Dice `0.9349`, IoU `0.8778`, Precision `0.9398`, Recall `0.9301`.
  - `Gland`: Dice `0.9104`, IoU `0.8355`, Precision `0.9040`, Recall `0.9169`.
* **Key Insight:** Both `CFFA` (`0.9227`) and `DFA` (`0.9222`) jump **`+0.047`** over `Base w/ FL` (`0.8750`), and are virtually tied on near-balanced CRAG (single seed). Multi-seed runs (`123`, `2026`) and `crag_hcfa` are needed to separate them.
* **Artifacts:** `02_dfa_reproduction/outputs/crag_cffa_seed42/{test_metrics.json, val_metrics.json, history.csv, bias_history.csv, resolved_config.json, test_predictions.png}`; checkpoints saved on Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/crag_cffa_seed42/`).

### [CYCLE-09]: Phase 2 CRAG HCFA Baseline — `crag_hcfa` (Seed 42, 2-Stage Complete)
* **Split:** Identical `CRAG_cv.csv` split (138 train / 35 val / 40 test).
* **Execution:** Colab `NVIDIA L4` (22.0 GB), `batch_size=2, accum=2` (eff_bs=4), 60 epochs, `cosine` LR, fixed HCFA bias `[0.0, -1.3657, -1.4071]` derived from normalized Stage-1 `p=(0.494815, 0.505185)`, `focal_cof=0.125, dice_cof=0.875, iou_cof=0.0`, `QUIET_PROGRESS=True`.
* **Validation Peak (Epoch 39, `best-ep38-mdice0.8969.ckpt`):** `Val mDice = 0.8969`, `Val mIoU = 0.8131` (`Non-gland 0.8877`, `Gland 0.9060`).
* **Held-Out Test Metrics (`test_metrics.json`):**
  - Overall: `mDice = 0.9196` (`+0.0390` vs Paper Table 1 `0.8806`), `mIoU = 0.8514` (`+0.0646` vs Paper `0.7868`).
  - `Non-gland`: Dice `0.9309`, IoU `0.8708`, Precision `0.9510`, Recall `0.9117`.
  - `Gland`: Dice `0.9083`, IoU `0.8321`, Precision `0.8836`, Recall `0.9345`.
* **5-Method Seed-42 Synthesis:** Completes all 5 CRAG methods (`outputs/crag_reproduction_summary.csv`). All 3 `focal_fusion` models (`CFFA 0.9227`, `DFA 0.9222`, `HCFA 0.9196`) beat non-focal `fusion` baselines (`Base w/o FL 0.8875`, `Base w/ FL 0.8750`) by **`+3.5%` to `+4.8%`** Test mDice driven primarily by a **`+7.6` to `+9.6`-point Gland Precision jump** (`0.8076–0.8302` → `0.8836–0.9040`), while clustering within `0.003` mDice of each other. Controlled zero-bias `focal_fusion` ablation is needed to isolate fresh decoder init vs. attention bias.
* **Artifacts:** `02_dfa_reproduction/outputs/crag_hcfa_seed42/{test_metrics.json, val_metrics.json, history.csv, bias_history.csv, resolved_config.json, test_predictions.png}`; checkpoints saved on Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/crag_hcfa_seed42/`).
