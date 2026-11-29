# Digital Pathology Segmentation Thesis (BCSS)

Computational pathology semantic segmentation research (NIT Patna — Pragyan Prayas Jena & Ishuvi Misra, supervised by Dr. Partha Pratim Sarangi and Dr. Deepak Ranjan Nayak).

## Repository Layout

* `01_supervised_baselines/` — Stage 1 (Meeting 1): Pure PyTorch 5-class **fully supervised** baselines on BCSS (`U-Net`, `TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, `DeepLabV3`).
* `02_wsss_sshr/` — Stage 2 (Main Thesis): Weakly Supervised Semantic Segmentation (`SSHR` + `DFA-Imbalance`), completely decoupled from Stage 1.
* `.memory/` — Shared project state across all Antigravity sessions (`DECISION_GRAPH.md`, `SYSTEM_STATE.md`, `ITERATIONS.md`).
* `manuscript/` — LaTeX thesis draft and reference papers (`3170_paper.pdf` = SSHR, `6050_paper.pdf` = DFA-Imbalance).

## Quick Setup (Windows & macOS)

Requires Python 3.10+ (recommended via [`uv`](https://docs.astral.sh/uv/) or standard `venv`).

**Windows (PowerShell):**
```powershell
git clone https://github.com/Red-Pathfinder/Thesis.git
cd Thesis
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 01_supervised_baselines\requirements.txt pytest
pytest 01_supervised_baselines\tests\test_baseline.py -v
```

**macOS / Linux:**
```bash
git clone https://github.com/Red-Pathfinder/Thesis.git
cd Thesis
uv venv .venv && source .venv/bin/activate   # or python3 -m venv .venv
pip install -r 01_supervised_baselines/requirements.txt pytest
pytest 01_supervised_baselines/tests/test_baseline.py -v
```

See [01_supervised_baselines/README.md](01_supervised_baselines/README.md) and [01_supervised_baselines/HANDOFF_PROMPT.md](01_supervised_baselines/HANDOFF_PROMPT.md) for GPU training on Google Colab / Kaggle and multi-developer collaboration rules.
