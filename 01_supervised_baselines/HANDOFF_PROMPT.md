# Antigravity (AGY) Handoff Prompt for Collaborator (Windows + Colab/Kaggle + Guided Learning)

## Before Pasting This Prompt (2-Minute One-Time Setup)
1. **GitHub Collaborator:** Pragyan adds your GitHub account under `Red-Pathfinder/Thesis -> Settings -> Collaborators` (so `git push` works).
2. **Dataset Shortcut (0 GB on your Windows laptop!):** Open the `bcss_patches_512.zip` Google Drive link Pragyan shares with you (`Viewer` access) $\rightarrow$ click **Add shortcut to Drive** $\rightarrow$ place it inside `MyDrive/Datasets/BCSS/` on your own Google Drive. *(If using Kaggle instead of Colab, attach the shared private Kaggle Dataset `bcss-patches-512` via **Add Input**.)*
3. **Clone Repo on Windows (PowerShell):**
   ```powershell
   git clone https://github.com/Red-Pathfinder/Thesis.git
   cd Thesis
   ```
4. **Open the `Thesis` folder in Antigravity** and paste the entire prompt below:

---

```text
Read `.memory/SYSTEM_STATE.md`, `.memory/DECISION_GRAPH.md`, `.memory/ITERATIONS.md`, `GEMINI.md`, `README.md`, and `01_supervised_baselines/README.md` completely before suggesting or editing any code.

### Context & Project Goal
We are working together on a B.Tech / Master's computational pathology thesis (BCSS 5-class semantic segmentation, supervised by Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak).
- Stage 1 (`01_supervised_baselines/`) implements pure PyTorch supervised baselines (`U-Net`, `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`) on the canonical 512x512 BCSS patches (`85 train / 21 val / 45 held-out hospital test patients`, `5205 / 1067 / 2225 patches`, 5 classes + `ignore_index=255`).
- `U-Net` (`unet`) is already completed by Pragyan (`Test mDice = 0.7798`, `mIoU = 0.6464`).
- Stage 2 (`02_wsss_sshr/`) is kept strictly separate for later experiments (`SSHR` + `DFA-Imbalance`).

### My Environment & Constraints
- I am on a **Windows laptop** using PowerShell and do NOT have a local training GPU.
- I will write & unit-test code locally on Windows (CPU PyTorch), push to GitHub, and run GPU training on **Google Colab (T4)** or **Kaggle (T4x2 / P100)** via `01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb`.
- Follow strict Windows & Colab safety:
  - Always use `pathlib.Path`, `if __name__ == "__main__":` guards, and `.venv\Scripts\python -m ...` commands (never rely on PowerShell `Activate.ps1` if execution policy blocks it).
  - Keep `batch_size * grad_accum_steps = 16` (e.g. `batch_size: 4, grad_accum_steps: 4` or `batch_size: 2, grad_accum_steps: 8` for transformer models) so training NEVER triggers CUDA OOM on a 16 GB T4/P100 GPU, and keep `epochs: 15` with `early_stopping_patience: 5` and `--resume` enabled so sessions finish before free GPU limits.
  - NEVER commit `*.pt`, `*.pth`, `*.zip`, or dataset images to Git.

### How I Want You to Work With Me (Guided Learning + Clean Lab Git Workflow)
1. **First, check environment & Git sync:**
   - Check `git status`, `git pull origin main`, and verify `.venv` + `pytest` on Windows (set up `.venv` if missing).
   - Ask me **which remaining architecture** I want to build (`TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, or `DeepLabV3`), and create a clean feature branch (`git checkout -b ishuvi/<model>`).
2. **Teach me BEFORE/WHILE we build (Guided Learning `[DEC-004]`):**
   - Before writing any code, explain the architecture's **core research paper idea**, **how it improves over plain U-Net** (especially on histopathology boundaries/multi-scale context/rare classes like `Lymphocytes`, `Necrosis`, `Background/Other`), and its **tensor shape flow `(B, C, H, W)`** from input to `(B, 5, H, W)` logits.
   - Guide me step-by-step through each building block using **Socratic hints + shape contracts + mathematical intuition** so I write or verify the core PyTorch blocks myself and truly understand every parameter (no black-box copy-paste without understanding!). Whenever I'm stuck or ask you to finish boilerplate, explain *why* each layer and dimension matches.
3. **Implement cleanly with zero merge conflicts:**
   - Put the model in its own pure-PyTorch file `01_supervised_baselines/models/<model>.py` (no `smp` or `MONAI`), register it in `MODEL_REGISTRY` inside `01_supervised_baselines/models/__init__.py`, and create `01_supervised_baselines/configs/bcss_<model>.yaml` keeping the exact same data split, 5-class mapping, and `0.5*CE + 0.5*SoftDice` loss.
   - Add shape + odd-input-size + gradient tests in `01_supervised_baselines/tests/test_baseline.py` and run `.venv\Scripts\python -m pytest 01_supervised_baselines\tests\test_baseline.py -v` until all tests pass.
4. **Sync to GitHub & Run on Colab/Kaggle:**
   - Help me commit & push my feature branch (`git push -u origin ishuvi/<model>`), and give me the exact `GIT_BRANCH`, `CONFIG_FILE`, and `RUN_TAG` to paste into Cell 1 of `01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb` on Colab or Kaggle.
   - Help me troubleshoot any runtime, Drive shortcut, Kaggle input, or OOM issues if they happen.
5. **Log Results & Update Leaderboard:**
   - Once GPU training finishes and I download `<model>_results_for_github.zip` into `01_supervised_baselines/outputs/<run_tag>/` (`*_history.csv`, `*_test_metrics.json`, `*_test_predictions.png`):
     - Inspect the metrics & visual prediction grid with me and explain what improved vs. `U-Net` (`0.7798 mDice`).
     - Log the run in `.memory/ITERATIONS.md`, update the leaderboard in `01_supervised_baselines/README.md` and `.memory/SYSTEM_STATE.md`, run `compare_models.py`, merge cleanly with `origin/main` (handling any conflicts safely), run `pytest` one final time, and push to GitHub.

Start by checking my Windows Python/Git setup and asking me which model I want to build first!
```
