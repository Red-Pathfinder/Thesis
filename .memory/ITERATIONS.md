# Iterations & Experiment Run Log

Tracks every experimental benchmark cycle, hyperparameter variation, and outcome.

---

## Log Template

| Cycle | Date | Target / Hypothesis | Configuration | Metric Result (mDice / mIoU) | Status | Notes |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **00** | 2026-11-07 | Environment setup & pipeline verification | `baseline_unet_bcss.yaml` | Pending | [INITIALIZED] | Workspace and decision ledger configured. |
| **01** | 2026-11-29 | 5-Class Supervised U-Net Baseline on BCSS (Colab T4) | `bcss_unet.yaml` (15 epochs, bs=4x4, CE+SoftDice) | `0.7798` / `0.6464` (Test) | [COMPLETED] | Best Val mDice `0.7849` at epoch 14; zero leakage across 151 patients. |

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
