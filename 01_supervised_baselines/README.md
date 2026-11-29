# Stage 1: Fully Supervised 5-Class BCSS Baselines (Pure PyTorch)

This directory is completely self-contained so Stage 1 exploratory models never tangle with Stage 2 (`02_wsss_sshr/`).

## Meeting 1 Contract
* **Dataset:** `PathologyDataScience/BCSS` (151 patients, 0.25 MPP)
* **5 Classes + Ignore:**
  * `0`: `Background/Other` (raw `5,6,8,9,12,13,14,16,17,18,21`)
  * `1`: `Tumor` (raw `1, 19, 20`)
  * `2`: `Stroma` (raw `2`)
  * `3`: `Lymphocytes` (raw `3, 10, 11`)
  * `4`: `Necrosis` (raw `4`)
  * `255`: `ignore_index` (raw `0 outside_roi`, `7 exclude`, `15 undetermined`)
* **Strict Patient-Level Split (`[DEC-003]`):** Official Amgad et al. (2019) held-out hospital TSS codes `OL, LL, E2, EW, GM, S3` (`45` test patients, `2,225` patches); remaining `106` patients split 80/20 (`85` train / `5,205` patches, `21` val / `1,067` patches).
* **Loss & Metrics:** `0.5 * CrossEntropy(ignore_index=255) + 0.5 * SoftDice` evaluated via global confusion-matrix `mIoU`, `mDice`, and class-wise Dice.

## Current Leaderboard

| Model | Test mDice | Test mIoU | Tumor Dice | Stroma Dice | Lymphocytes Dice | Necrosis Dice | Bg/Other Dice | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **U-Net** (`unet`) | `0.7798` | `0.6464` | `0.8823` | `0.8277` | `0.7725` | `0.7836` | `0.6328` | Done (`[CYCLE-01]`) |
| `TransUNet` | — | — | — | — | — | — | — | Planned |
| `UNet++` | — | — | — | — | — | — | — | Planned |
| `ResUNet` | — | — | — | — | — | — | — | Planned |
| `Swin-UNet` | — | — | — | — | — | — | — | Planned |
| `DeepLabV3` | — | — | — | — | — | — | — | Planned |

## Zero-Conflict Collaboration Workflow (Windows / Mac + Colab / Kaggle)

1. **Pull latest first:** `git pull origin main`
2. **Add your model in its own file:** Create `01_supervised_baselines/models/<model_name>.py` (pure PyTorch `nn.Module`, input `(B, 3, H, W) -> logits (B, 5, H, W)`), register it in `models/__init__.py`, and add `configs/bcss_<model_name>.yaml`.
3. **Verify locally (CPU/Windows/Mac):** Add a shape test in `tests/test_baseline.py` and run `pytest 01_supervised_baselines/tests/test_baseline.py -v`.
4. **Push code, then train on GPU:** Commit & push your model + config, then open `notebooks/Run_Baseline_Colab_Kaggle.ipynb` on **Colab (T4)** or **Kaggle (T4x2 / P100)**, set `CONFIG_FILE` and `RUN_TAG`, and click **Run all**.
5. **Commit lightweight results (NEVER `*.pt` weights!):** Copy back only `<model>_history.csv`, `<model>_test_metrics.json`, and `<model>_test_predictions.png` into `01_supervised_baselines/outputs/<model>_bcss/`, log the run in `.memory/ITERATIONS.md`, run `python 01_supervised_baselines/compare_models.py`, and push!
