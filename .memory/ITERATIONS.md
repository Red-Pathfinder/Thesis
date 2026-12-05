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
