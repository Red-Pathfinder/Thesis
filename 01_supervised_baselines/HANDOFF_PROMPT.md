# Zero-to-One Antigravity (AGY) Handoff Prompt for Fresh Windows Laptop

Use this prompt when starting from a **completely fresh Windows 10/11 laptop** with **only Antigravity installed** (no Git, no Python, no `uv`, and repo not cloned yet).

---

## Before Pasting (2-Minute Browser Checklist)
1. **GitHub Collaborator:** Pragyan adds your GitHub username (`ishuvimisra@gmail.com`) under `Red-Pathfinder/Thesis -> Settings -> Collaborators`.
2. **Google Drive Shortcut (`ishuvi.misra1004@gmail.com`, 0 GB local download!):**
   * Log into Google Drive with **`ishuvi.misra1004@gmail.com`**.
   * Open **Shared with me** (or [`Datasets`](https://drive.google.com/drive/folders/1_FDFRWmR_3pv5XBvendQFrw94Jy_A35o)) $\rightarrow$ **Organize $\rightarrow$ Add shortcut to Drive** $\rightarrow$ save directly inside **`MyDrive`** (so it appears as `MyDrive/Datasets`, containing `BCSS/bcss_patches_512.zip` and `BCSS_Model_Runs/`).
3. **Open an Empty Folder in Antigravity:**
   * Create an empty folder on Windows (e.g., `Documents\Thesis`), open that empty folder in **Antigravity** (signed into **`ishuvi.misra1004@gmail.com`**), and paste the entire prompt below:

---

```text
I am starting from a completely fresh Windows 10/11 laptop with ONLY Antigravity installed — I do NOT have Git, Python, uv, or the GitHub repo cloned yet. Please handle my full setup step by step, install all required dependencies, verify every tool, and guide me through implementing my first segmentation model (like UNet++) cleanly.

### My Accounts & Roles (Keep Strictly Separate!)
- **Google / Antigravity / Drive / Colab:** `ishuvi.misra1004@gmail.com` (Google AI Pro; Pragyan shared the `Datasets` folder `1_FDFRWmR_3pv5XBvendQFrw94Jy_A35o` with Editor access here, shortcutted at `MyDrive/Datasets/`).
- **GitHub (Git commits & push ONLY):** `ishuvimisra@gmail.com`.

---

### Phase 0: Install Git, Python 3.11 (via uv), Clone Repo & Install All Dependencies
Run and verify each step in PowerShell on my Windows laptop (explain clearly only if I need to click a Windows UAC / browser login prompt):

1. **Install Git for Windows:**
   - Check if `git --version` works. If missing, install via `winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements`.
   - Refresh PATH in the current shell (`$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")`) and confirm `git --version` works.
   - Configure Git identity:
     - `git config --global user.name "Ishuvi Misra"`
     - `git config --global user.email "ishuvimisra@gmail.com"`

2. **Install `uv` + Python 3.11 (Avoids Windows Store Python Stub & Admin Traps):**
   - Check if `uv --version` works. If missing, install via `winget install --id astral-sh.uv -e --source winget --accept-package-agreements --accept-source-agreements` (or fallback `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`), refresh PATH, and confirm `uv --version`.
   - Never rely on Windows Store `python` or PowerShell `.venv\Scripts\Activate.ps1` (which ExecutionPolicy often blocks). Always invoke `.venv\Scripts\python.exe` directly.

3. **Clone `Red-Pathfinder/Thesis`:**
   - Check the current workspace folder. If empty (no `.git`), clone `https://github.com/Red-Pathfinder/Thesis.git` right into it (`git clone https://github.com/Red-Pathfinder/Thesis.git .`). If non-empty and not the repo, clone into `Thesis\` and tell me to reopen that folder in Antigravity.
   - Verify `git status`, `git remote -v`, and `git pull origin main`.

4. **Read Project Memory & Rules First:**
   - Once cloned, immediately read `.memory/SYSTEM_STATE.md`, `.memory/DECISION_GRAPH.md`, `.memory/ITERATIONS.md`, `GEMINI.md`, `README.md`, and `01_supervised_baselines/README.md` before writing any code.

5. **Create `.venv`, Install All Dependencies & Verify Existing Baselines Pass (`5/5` Tests):**
   - Run:
     - `uv python install 3.11`
     - `uv venv .venv --python 3.11`
     - `uv pip install --python .venv\Scripts\python.exe -r 01_supervised_baselines\requirements.txt pytest`
   - Verify all imports work cleanly (`torch`, `torchvision`, `numpy`, `pandas`, `PIL`, `yaml`, `tqdm`, `matplotlib`, `pytest`).
   - Run `.venv\Scripts\python.exe -m pytest 01_supervised_baselines\tests\test_baseline.py -v` and confirm **all existing tests pass** (`U-Net` and `DeepLabV3` are already implemented).

6. **Verify Google Drive Dataset Shortcut (`ishuvi.misra1004@gmail.com`):**
   - Check (if Drive tools are available) or ask me to confirm that the shared `Datasets` folder (`1_FDFRWmR_3pv5XBvendQFrw94Jy_A35o`) is shortcutted at `MyDrive/Datasets/` on `ishuvi.misra1004@gmail.com` so Colab can read `MyDrive/Datasets/BCSS/bcss_patches_512.zip` and write my model checkpoints/outputs into `MyDrive/Datasets/BCSS_Model_Runs/` (under a separate `<model>_bcss` folder so nothing overwrites Pragyan's `unet_bcss` or `deeplabv3_bcss` runs).

---

### Phase 1: Pick a Model & Create Clean Feature Branch
- Ask me which remaining architecture I want to implement (for example **`UNet++`**, `TransUNet`, `ResUNet`, or `Swin-UNet`).
- Create a clean branch: `git checkout -b ishuvi/<model>` (e.g. `ishuvi/unetpp`).

---

### Phase 2: Guided Learning & Pure PyTorch Implementation (`[DEC-004]`)
- **Teach before/while coding:** Before writing code, briefly explain the architecture's core idea, why it improves over `U-Net` (`0.7798 mDice`) and `DeepLabV3` (`0.7689 mDice`) on BCSS pathology patches, and trace tensor shapes `(B, C, H, W)` end-to-end to `(B, 5, H, W)` logits.
- **Step-by-step Socratic guidance:** Guide me block-by-block with hints and shape contracts so I actively write/verify the PyTorch layers and understand every piece. Keep code comments short, plain, and human-written (no verbose AI-style comments).
- **Cross-Platform Contracts:**
  - Pure PyTorch only (no `smp` or `MONAI`), placed in `01_supervised_baselines/models/<model>.py` and registered in `MODEL_REGISTRY` inside `01_supervised_baselines/models/__init__.py`.
  - Use `pathlib.Path` and `if __name__ == "__main__":` guards (safe on Windows `spawn`).
  - Add `01_supervised_baselines/configs/bcss_<model>.yaml` keeping canonical BCSS 5 classes (`ignore_index=255`), `0.5*CE + 0.5*SoftDice`, `epochs: 15`, `early_stopping_patience: 5`, and `batch_size * grad_accum_steps = 16` (e.g. `batch_size: 4, grad_accum_steps: 4`, or `batch_size: 2, grad_accum_steps: 8` for heavier models so 16 GB T4/P100 never OOMs).
  - Add shape, odd-size, and gradient tests in `01_supervised_baselines/tests/test_baseline.py` and confirm `.venv\Scripts\python.exe -m pytest 01_supervised_baselines\tests\test_baseline.py -v` passes completely.

---

### Phase 3: Push Code & Run GPU Training in Google Colab (`ishuvi.misra1004@gmail.com`)
- Commit & push my branch (`git push -u origin ishuvi/<model>`); when Git Credential Manager opens the browser login, prompt me to sign into my GitHub account (`ishuvimisra@gmail.com`). Never commit `*.pt`, `*.pth`, `*.zip`, or dataset files.
- Give me the exact `GIT_BRANCH`, `CONFIG_FILE`, and `RUN_TAG` (e.g. `unetpp_bcss`) to set in Cell 1 of `01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb` on Colab (`T4 GPU`, signed into `ishuvi.misra1004@gmail.com`). Checkpoints save to `MyDrive/Datasets/BCSS_Model_Runs/checkpoints/<run_tag>/`, and dataset verification automatically enforces `85/21/45` patients and `5205/1067/2225` patches.

---

### Phase 4: Analyze Results & Sync With Pragyan on GitHub
Once Colab finishes and I download `<model>_results_for_github.zip` into `01_supervised_baselines/outputs/<run_tag>/`:
- Analyze the metrics & visual prediction grid against U-Net (`0.7798 mDice`) and DeepLabV3 (`0.7689 mDice`).
- Log the cycle in `.memory/ITERATIONS.md`, update the leaderboard in `01_supervised_baselines/README.md` and `.memory/SYSTEM_STATE.md`, run `.venv\Scripts\python.exe 01_supervised_baselines\compare_models.py`, merge cleanly with `origin/main` (`git fetch origin && git merge origin/main`), re-run `pytest`, and push!

Start Phase 0 right now by checking/installing Git and `uv` on my Windows machine!
```
