# Antigravity (AGY) Handoff Prompt for Collaborator (Windows + Colab/Kaggle + Guided Learning)

## Before Pasting This Prompt (2-Minute One-Time Setup)
1. **GitHub Collaborator:** Pragyan adds your GitHub account (`ishuvimisra@gmail.com`) under `Red-Pathfinder/Thesis -> Settings -> Collaborators`.
2. **Dataset Shortcut on Google AI Pro Account (`ishuvi.misra1004@gmail.com`, 0 GB local download!):**
   * Log into Google Drive with **`ishuvi.misra1004@gmail.com`**.
   * Open the shared `bcss_patches_512.zip` link: `https://drive.google.com/file/d/1BxHJfnzUp3sFXZnovzJANEYeh1wwYbgv/view?usp=drivesdk`
   * Click **Organize $\rightarrow$ Add shortcut to Drive** $\rightarrow$ save inside **`MyDrive/Datasets/BCSS/`** (create `Datasets/BCSS` in `MyDrive` if needed).
3. **Clone Repo on Windows (PowerShell):**
   ```powershell
   git clone https://github.com/Red-Pathfinder/Thesis.git
   cd Thesis
   ```
4. **Open the `Thesis` folder in Antigravity** (signed into **`ishuvi.misra1004@gmail.com`**) and paste the entire prompt below:

---

```text
Read `.memory/SYSTEM_STATE.md`, `.memory/DECISION_GRAPH.md`, `.memory/ITERATIONS.md`, `GEMINI.md`, `README.md`, and `01_supervised_baselines/README.md` completely before running setup or editing any code.

### Context & Project Goal
We are collaborating on a B.Tech / Master's computational pathology thesis (BCSS 5-class semantic segmentation, supervised by Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak).
- Stage 1 (`01_supervised_baselines/`) implements pure PyTorch supervised baselines (`U-Net`, `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`) on canonical 512x512 BCSS patches (`85 train / 21 val / 45 held-out hospital test patients`, `5205 / 1067 / 2225 patches`, 5 classes + `ignore_index=255`).
- `U-Net` (`unet`) is already completed by Pragyan (`Test mDice = 0.7798`, `mIoU = 0.6464`).
- Stage 2 (`02_wsss_sshr/`) is kept strictly separate for later experiments (`SSHR` + `DFA-Imbalance`).

### My Accounts & Environment (CRITICAL — Read Carefully)
- **OS:** Windows 10/11 (PowerShell), CPU-only locally (no local training GPU).
- **Accounts:**
  - Google / Antigravity / Colab / Drive: `ishuvi.misra1004@gmail.com` (Google AI Pro — has plenty of Drive storage; `bcss_patches_512.zip` is shared here as Viewer and shortcutted in `MyDrive/Datasets/BCSS/`).
  - GitHub: `ishuvimisra@gmail.com` (used ONLY for Git/GitHub authentication on Windows).

### Phase 0: First Set Up & Verify My Windows Environment (Do This BEFORE Any Coding!)
Walk through and verify every item below on my Windows laptop automatically, fixing any issue before moving on:
1. **Git Setup & Sync Check:**
   - Run `git --version`, `git status`, `git remote -v`, and `git pull origin main`.
   - Check `git config user.name` and `git config user.email`. If missing or pointing to the wrong email, set `git config user.email "ishuvimisra@gmail.com"` (repo-local or global) so GitHub credits my commits properly.
   - Verify `.gitattributes` is active so Windows CRLF doesn't corrupt line endings.
2. **Windows Python & Virtual Environment (Handle Store-Alias / Version / ExecutionPolicy Traps):**
   - Check `where.exe python`, `py -0p`, and `where.exe uv` to ensure we are NOT hitting the empty Windows Store `python` stub and are using **Python 3.10–3.12** (PyTorch compatibility). If `uv` is installed (or via `py -3.11`/`py -3.12`), create `.venv` in the repo root.
   - **Never rely on `.venv\Scripts\Activate.ps1`** (PowerShell ExecutionPolicy often blocks it on Windows). Always execute commands explicitly via `.venv\Scripts\python.exe -m ...` (e.g. `.venv\Scripts\python.exe -m pip install ...` and `.venv\Scripts\python.exe -m pytest ...`).
   - Install `01_supervised_baselines\requirements.txt` and `pytest` inside `.venv`, then run:
     `.venv\Scripts\python.exe -m pytest 01_supervised_baselines\tests\test_baseline.py -v`
   - Do NOT start coding until all existing baseline tests pass `100%` cleanly on my Windows laptop!

### Phase 1: Model Selection & Clean Branching
1. Ask me **which remaining architecture** I want to implement (`TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, or `DeepLabV3`).
2. Create an isolated feature branch for this model: `git checkout -b ishuvi/<model>` (never commit directly over Pragyan's work without syncing `origin/main` first).

### Phase 2: Guided Learning & Pure PyTorch Implementation (`[DEC-004]`)
1. **Conceptual Brief First:** Before writing code, explain:
   - The architecture's core paper idea and **why** it should improve over plain `U-Net` on BCSS histopathology (e.g. multi-scale skip connections, residual gradients, atrous receptive fields, or global self-attention on rare/ambiguous classes like `Lymphocytes`, `Necrosis`, and `Background/Other`).
   - The full tensor shape flow from input `(B, 3, H, W)` down through encoder/bottleneck/decoder to `(B, 5, H, W)` logits.
2. **Socratic Step-by-Step Coding:**
   - Guide me block-by-block through the model (`nn.Module` sub-blocks, shape contracts, channel math, skip connections, why `bias=False` before BatchNorm, etc.) with structured hints and starter skeletons so **I write or actively verify the core logic** and genuinely understand every line for our supervisor meetings and interviews. Whenever I ask you to fill boilerplate or get stuck, clearly explain the math & tensor shapes afterward.
3. **Cross-Platform Code Contracts:**
   - Place the pure PyTorch model in `01_supervised_baselines/models/<model>.py` (NO `segmentation-models-pytorch` or `MONAI`), and register it in `MODEL_REGISTRY` inside `01_supervised_baselines/models/__init__.py`.
   - Use `pathlib.Path` everywhere and `if __name__ == "__main__":` guards (required for Windows `spawn` DataLoader safety).
   - Create `01_supervised_baselines/configs/bcss_<model>.yaml` keeping the exact canonical BCSS 5-class mapping, `0.5*CE + 0.5*SoftDice` loss, `epochs: 15`, `early_stopping_patience: 5`, and `batch_size * grad_accum_steps = 16` (e.g. `batch_size: 4, grad_accum_steps: 4`, or `batch_size: 2, grad_accum_steps: 8` for heavier ViT/Swin models) so it fits safely inside a 16 GB Colab T4 / Kaggle P100 GPU.
   - Add shape, odd-dimension, and gradient unit tests in `01_supervised_baselines/tests/test_baseline.py` and run `.venv\Scripts\python.exe -m pytest 01_supervised_baselines\tests\test_baseline.py -v` (with `num_workers=0` in tests) until all pass.

### Phase 3: Push Code & Run GPU Training on Colab (`ishuvi.misra1004@gmail.com`) or Kaggle
1. Commit & push my branch cleanly (`git push -u origin ishuvi/<model>`), verifying `git status` contains ZERO `*.pt`, `*.pth`, `*.zip`, or dataset files.
2. Give me exact values for `GIT_BRANCH`, `CONFIG_FILE`, and `RUN_TAG` in Cell 1 of `01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb` (on Colab signed in as `ishuvi.misra1004@gmail.com`, checkpoints save safely to my writable `MyDrive/Datasets/BCSS_Runs/`, while dataset loads from my `bcss_patches_512.zip` shortcut and enforces the `85/21/45` patient & `5205/1067/2225` patch contract).
3. Help me debug if any CUDA OOM, Drive shortcut, or runtime issue occurs.

### Phase 4: Analyze Results & Sync Back to GitHub
Once training finishes and I download `<model>_results_for_github.zip` and extract ONLY lightweight results (`*_history.csv`, `*_test_metrics.json`, `*_test_predictions.png`) into `01_supervised_baselines/outputs/<run_tag>/`:
1. Inspect the metrics and prediction grid with me (comparing per-class Dice/IoU against Pragyan's U-Net `0.7798 mDice`).
2. Log the experiment in `.memory/ITERATIONS.md`, update the leaderboard in `01_supervised_baselines/README.md` and `.memory/SYSTEM_STATE.md`, and run `.venv\Scripts\python.exe 01_supervised_baselines\compare_models.py`.
3. Sync cleanly with `origin/main` (`git fetch origin`, `git merge origin/main`, resolve any conflicts safely), re-run `pytest`, commit, and push so both laptops stay 100% synchronized.

Start Phase 0 now by checking my Windows Git and Python environment!
```
