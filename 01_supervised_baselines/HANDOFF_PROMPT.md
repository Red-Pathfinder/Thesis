# Antigravity Handoff Prompt for Collaborator (Windows / Mac)

Clone the repository (`git clone https://github.com/Red-Pathfinder/Thesis.git`), open the `Thesis` folder in **Antigravity**, and paste the prompt below:

---

```text
Read `.memory/SYSTEM_STATE.md`, `.memory/DECISION_GRAPH.md`, `.memory/ITERATIONS.md`, `GEMINI.md`, and `01_supervised_baselines/README.md` before making any changes.

Context:
We are implementing Stage 1 fully supervised 5-class segmentation baselines on the BCSS dataset (`PathologyDataScience/BCSS`, 512x512 patches, official Amgad-2019 held-out TSS test split `OL, LL, E2, EW, GM, S3`, `ignore_index=255`). U-Net (`unet`) is already completed (`Test mDice = 0.7798`, `mIoU = 0.6464`).

My task:
I am working on a Windows laptop and will run GPU training on Google Colab or Kaggle. Ask me which of the remaining architectures I want to implement right now (`TransUNet`, `UNet++`, `ResUNet`, `Swin-UNet`, or `DeepLabV3`), then:
1. Implement that architecture in pure PyTorch inside its own file `01_supervised_baselines/models/<model>.py` (no `smp` or `MONAI`, exact `(B, 3, H, W) -> (B, 5, H, W)` shape contract) and register it in `01_supervised_baselines/models/__init__.py`.
2. Create a matching config `01_supervised_baselines/configs/bcss_<model>.yaml` keeping the exact same data split, 5-class mapping, `CE + SoftDice` loss, `epochs: 15`, and `batch_size * grad_accum_steps = 16` so it fits safely on a 16 GB T4/P100 GPU.
3. Add a unit shape/gradient test in `01_supervised_baselines/tests/test_baseline.py` and run `pytest` locally on Windows to verify all tests pass.
4. Keep everything Windows/Colab/Kaggle compatible (`pathlib.Path`, `if __name__ == "__main__":` guards), update `01_supervised_baselines/notebooks/Run_Baseline_Colab_Kaggle.ipynb` (or explain the exact `CONFIG_FILE` and `RUN_TAG` to run), and never commit `*.pt` checkpoints or dataset files to Git.
5. Once I finish training and bring back `*_history.csv`, `*_test_metrics.json`, and `*_test_predictions.png` into `01_supervised_baselines/outputs/<model>_bcss/`, log the results in `.memory/ITERATIONS.md`, run `python 01_supervised_baselines/compare_models.py`, and help me commit & push cleanly to GitHub.
```
