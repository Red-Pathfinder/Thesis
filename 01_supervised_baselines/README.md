# Stage 1: Fully Supervised 5-Class BCSS Baselines (Pure PyTorch)

Self-contained benchmark suite for Meeting 1 so Stage 1 exploratory models never tangle with Stage 2 (`02_wsss_sshr/`).

## Canonical Dataset Contract (Do Not Modify!)
To ensure **100% apples-to-apples comparisons** across every collaborator and architecture:
* **Source:** `PathologyDataScience/BCSS` (151 patients, 0.25 MPP)
* **5 Classes + Ignore:**
  * `0`: `Background/Other` (raw `5,6,8,9,12,13,14,16,17,18,21`)
  * `1`: `Tumor` (raw `1, 19, 20`)
  * `2`: `Stroma` (raw `2`)
  * `3`: `Lymphocytes` (raw `3, 10, 11`)
  * `4`: `Necrosis` (raw `4`)
  * `255`: `ignore_index` (raw `0 outside_roi`, `7 exclude`, `15 undetermined`)
* **Strict Patient-Level Split (`[DEC-003]`):**
  * `train`: **85 patients / 5,205 patches**
  * `val`: **21 patients / 1,067 patches**
  * `test`: **45 patients / 2,225 patches** (official Amgad et al. held-out TSS codes `OL, LL, E2, EW, GM, S3`)
* **Loss & Metrics:** `0.5 * CrossEntropy(ignore_index=255) + 0.5 * SoftDice`, evaluated via global confusion-matrix `mIoU`, `mDice`, and per-class Dice.
* **Canonical Archive:** `bcss_patches_512.zip` (`4,293,035,238` bytes, stored on Google Drive ID `1BxHJfnzUp3sFXZnovzJANEYeh1wwYbgv`).

---

## Current Benchmark Leaderboard

| Model | Test mDice | Test mIoU | Tumor Dice | Stroma Dice | Lymphocytes Dice | Necrosis Dice | Bg/Other Dice | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **U-Net** (`unet`) | `0.7798` | `0.6464` | `0.8823` | `0.8277` | `0.7725` | `0.7836` | `0.6328` | Done (`[CYCLE-01]`) |
| **DeepLabV3** (`deeplabv3`) | `0.7689` | `0.6353` | `0.8846` | `0.8222` | `0.7728` | `0.7885` | `0.5766` | Done (`[CYCLE-02]`) |
| **TransUNet** (`transunet`) | `0.7748` | `0.6425` | `0.8849` | `0.8223` | `0.7675` | `0.8095` | `0.5897` | Done (`[CYCLE-04]`) |
| `UNet++` | — | — | — | — | — | — | — | Planned |
| **ResUNet** (`resunet`) | `0.7644` | `0.6257` | `0.8758` | `0.8178` | `0.7591` | `0.7372` | `0.6323` | Done (`[CYCLE-03]`) |
| **Swin-UNet** (`swinunet`) | — | — | — | — | — | — | — | Ready to Train (`bcss_swinunet.yaml`) |

---

## Lab Collaboration Rules (Zero Merge Conflicts, Windows + Colab + Kaggle)

1. **GitHub Access Check:** Pragyan (`Red-Pathfinder`) adds collaborator on GitHub (`Settings -> Collaborators`), **or** collaborator forks and opens Pull Requests.
2. **Branch Hygiene (Always sync before starting & before pushing):**
   ```powershell
   git checkout main
   git pull origin main
   git checkout -b <yourname>/<model>   # e.g. ishuvi/unetpp
   ```
3. **One Model = One File + One Config:**
   * Model file: `01_supervised_baselines/models/<model>.py` (pure PyTorch `nn.Module`, `(B, 3, H, W) -> (B, 5, H, W)`)
   * Register in `01_supervised_baselines/models/__init__.py` (`MODEL_REGISTRY`)
   * Config file: `01_supervised_baselines/configs/bcss_<model>.yaml` (`epochs: 15`, `batch_size * grad_accum_steps = 16` for 16 GB T4/P100 safety)
   * Unit test in `01_supervised_baselines/tests/test_baseline.py`
4. **GPU Training (One Universal Notebook for Both Colab & Kaggle):**
   * Push your branch first, then open **`01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb`** on **Colab (`T4 GPU`)** or **Kaggle (`T4 x2` / `P100` + Internet ON)**.
   * Set **`MODEL_NAME`** (e.g. `"transunet"`, `"unetpp"`, `"swinunet"`) and `GIT_BRANCH` in Cell 1 and click **Run All** (or **Save & Run All** on Kaggle so it keeps running even if you close your laptop!).
   * **Colab Dataset Shortcut Setup (One-Time, 0 GB downloaded to Windows):** Open Pragyan's shared `Datasets` folder (`1_FDFRWmR_3pv5XBvendQFrw94Jy_A35o`) $\rightarrow$ click **Organize / Add shortcut to Drive** $\rightarrow$ save directly inside **`MyDrive`** (so `/content/drive/MyDrive/Datasets/BCSS/bcss_patches_512.zip` and `/content/drive/MyDrive/Datasets/BCSS_Model_Runs/` resolve cleanly; each model writes to its own `<run_tag>` subfolder).
   * **Kaggle Dataset Setup (One-Time, Pure Data Only):** Run `notebooks/Push_Drive_To_Kaggle.ipynb` once on Colab free CPU to create your immutable `bcss-patches-512` Kaggle Dataset, then attach it via **+ Add Input** on every future Kaggle notebook run. *(To resume an interrupted Kaggle run, attach your previous Notebook Output via **+ Add Input -> Notebook Output**.)*
5. **Commit Lightweight Results Back to GitHub:**
   * Download `<model>_results_for_github.zip` from Colab/Kaggle and extract into `01_supervised_baselines/outputs/<run_tag>/` (`*_history.csv`, `*_test_metrics.json`, `*_test_predictions.png` — **NEVER commit `*.pt` weights!**).
   * Log the run in `.memory/ITERATIONS.md`, run `python 01_supervised_baselines/compare_models.py`, verify `pytest`, rebase/merge with `origin/main`, and push!
