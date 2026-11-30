# Digital Pathology Segmentation Thesis (BCSS)

Computational pathology semantic segmentation research (NIT Patna — Pragyan Prayas Jena & Ishuvi Misra, supervised by Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak).

## Repository Layout

* `01_supervised_baselines/` — Stage 1 (Meeting 1): Pure PyTorch 5-class **fully supervised** baselines on BCSS (`U-Net`, `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`).
* `02_wsss_sshr/` — Stage 2 (Main Thesis): Weakly Supervised Semantic Segmentation (`SSHR` + `DFA-Imbalance`), completely decoupled from Stage 1.
* `.memory/` — Shared project state across all Antigravity sessions (`DECISION_GRAPH.md`, `SYSTEM_STATE.md`, `ITERATIONS.md`).
* `manuscript/` — LaTeX thesis draft and reference papers (`3170_paper.pdf` = SSHR, `6050_paper.pdf` = DFA-Imbalance).

## Quick Local Setup (Windows & macOS)

Requires Python 3.10+ (CPU PyTorch locally for writing & testing code; GPU training runs on Colab or Kaggle).

**Windows (PowerShell):**
> Using `.venv\Scripts\python` directly avoids PowerShell `Set-ExecutionPolicy` errors.
```powershell
git clone https://github.com/Red-Pathfinder/Thesis.git
cd Thesis
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r 01_supervised_baselines\requirements.txt pytest
.venv\Scripts\python -m pytest 01_supervised_baselines\tests\test_baseline.py -v
```

**macOS / Linux:**
```bash
git clone https://github.com/Red-Pathfinder/Thesis.git
cd Thesis
uv venv .venv && source .venv/bin/activate   # or python3 -m venv .venv
pip install -r 01_supervised_baselines/requirements.txt pytest
python -m pytest 01_supervised_baselines/tests/test_baseline.py -v
```

## How Our Lab Workflow Works

1. **Code in GitHub, Heavy Data & Weights in Cloud Storage:** Never commit `.zip` datasets or `*.pt` checkpoints to Git. Both collaborators train on the exact same canonical `bcss_patches_512.zip` (`85/21/45` patients; `5,205/1,067/2,225` patches).
2. **Feature Branch per Model (Zero Merge Conflicts):** Work on `<your_name>/<model>` (e.g. `ishuvi/unetpp`), push your branch, verify tests pass, and merge cleanly into `main`.
3. **See [01_supervised_baselines/README.md](01_supervised_baselines/README.md) & [01_supervised_baselines/HANDOFF_PROMPT.md](01_supervised_baselines/HANDOFF_PROMPT.md)** for dataset sync steps, Colab/Kaggle GPU execution, and the Antigravity guided-learning prompt.
