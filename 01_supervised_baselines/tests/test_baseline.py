"""Unit and end-to-end smoke tests for 01_supervised_baselines."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASELINE_ROOT = Path(__file__).resolve().parents[1]
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

from data_prep.prepare_bcss import (
    assign_patient_splits,
    build_bcss_5class_lut,
    prepare_dataset,
)
from datasets.bcss_dataset import BCSSPatchDataset, verify_zero_patient_leakage
from compare_models import save_comparison_outputs
from losses_metrics import CombinedSegmentationLoss, SegmentationMeter, SoftDiceLoss
from models import build_model, build_model_from_config
from train import run_training
import yaml


def test_unet_shapes_and_odd_sizes() -> None:
    model = build_model("unet", in_channels=3, num_classes=5, base_channels=16, bilinear=True)
    for hw in [(512, 512), (260, 262)]:
        x = torch.randn(2, 3, hw[0], hw[1])
        logits = model(x)
        assert logits.shape == (2, 5, hw[0], hw[1])


def test_deeplabv3_shapes_odd_sizes_and_bs1_train() -> None:
    for stride in (16, 8):
        model = build_model(
            "deeplabv3",
            in_channels=3,
            num_classes=5,
            base_channels=16,
            aspp_channels=32,
            output_stride=stride,
        )
        model.train()
        # Verify batch_size=1 in train() mode does not crash ASPP global pooling
        x_bs1 = torch.randn(1, 3, 130, 134)
        out_bs1 = model(x_bs1)
        assert out_bs1.shape == (1, 5, 130, 134)

        x = torch.randn(2, 3, 256, 256)
        out = model(x)
        assert out.shape == (2, 5, 256, 256)
        out.sum().backward()

    # Verify YAML config builds DeepLabV3 cleanly
    with open(BASELINE_ROOT / "configs" / "bcss_deeplabv3.yaml") as f:
        cfg = yaml.safe_load(f)
    full_model = build_model_from_config(cfg["model"])
    assert full_model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)


def test_resunet_shapes_odd_sizes_and_gradients() -> None:
    for bilinear in (True, False):
        model = build_model(
            "resunet",
            in_channels=3,
            num_classes=5,
            base_channels=16,
            bilinear=bilinear,
            dropout=0.1,
        )
        model.train()
        for hw in [(256, 256), (131, 135)]:
            x = torch.randn(2, 3, hw[0], hw[1])
            out = model(x)
            assert out.shape == (2, 5, hw[0], hw[1])

        model.zero_grad(set_to_none=True)
        loss = model(torch.randn(2, 3, 128, 128)).sum()
        loss.backward()
        grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(g)) for g in grad_norms)

    with open(BASELINE_ROOT / "configs" / "bcss_resunet.yaml") as f:
        cfg = yaml.safe_load(f)
    full_model = build_model_from_config(cfg["model"])
    assert full_model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)


def test_transunet_shapes_odd_sizes_and_config() -> None:
    model = build_model(
        "transunet",
        in_channels=3,
        num_classes=5,
        base_channels=16,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        base_grid_size=8,
    )
    for hw in [(256, 256), (130, 134)]:
        x = torch.randn(2, 3, hw[0], hw[1])
        out = model(x)
        assert out.shape == (2, 5, hw[0], hw[1])
    out.sum().backward()

    with open(BASELINE_ROOT / "configs" / "bcss_transunet.yaml") as f:
        cfg = yaml.safe_load(f)
    full_model = build_model_from_config(cfg["model"])
    assert full_model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)


def test_swinunet_shapes_odd_sizes_and_config() -> None:
    model = build_model(
        "swinunet",
        in_channels=3,
        num_classes=5,
        embed_dim=24,
        depths=[2, 2, 2, 2],
        decoder_depths=[2, 2, 2],
        num_heads=[2, 4, 8, 12],
        window_size=4,
        dropout=0.1,
    )
    model.train()
    for hw in [(128, 128), (130, 135)]:
        x = torch.randn(2, 3, hw[0], hw[1])
        out = model(x)
        assert out.shape == (2, 5, hw[0], hw[1])

    model.zero_grad(set_to_none=True)
    loss = model(torch.randn(2, 3, 96, 96)).sum()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(g)) for g in grad_norms)

    with open(BASELINE_ROOT / "configs" / "bcss_swinunet.yaml") as f:
        cfg = yaml.safe_load(f)
    full_model = build_model_from_config(cfg["model"])
    assert full_model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)
    assert full_model(torch.randn(1, 3, 128, 128)).shape == (1, 5, 128, 128)


def test_losses_handle_ignore_index_and_gradients() -> None:
    logits = torch.randn(2, 5, 32, 32, requires_grad=True)
    targets = torch.randint(0, 5, (2, 32, 32))
    targets[0, :16, :] = 255  # half of first image ignored

    criterion = CombinedSegmentationLoss(num_classes=5, ignore_index=255)
    loss, parts = criterion(logits, targets)
    assert torch.isfinite(loss)
    assert parts["total"] >= 0.0
    loss.backward()
    assert logits.grad is not None

    # Edge case: all pixels ignored should return finite zero loss without NaN
    all_ignored = torch.full((2, 32, 32), 255, dtype=torch.long)
    dice = SoftDiceLoss(num_classes=5, ignore_index=255)
    assert float(dice(logits.detach(), all_ignored).item()) == 0.0


def test_segmentation_meter_exact_math() -> None:
    meter = SegmentationMeter(
        num_classes=3,
        class_names=["bg", "tumor", "stroma"],
        ignore_index=255,
    )
    # 2x2 patch: GT=[0, 1; 2, 255], Pred=[0, 2; 2, 1] -> ignore bottom-right
    targets = torch.tensor([[[0, 1], [2, 255]]], dtype=torch.long)
    logits = torch.zeros((1, 3, 2, 2), dtype=torch.float32)
    logits[0, 0, 0, 0] = 10.0  # pred 0 (TP for 0)
    logits[0, 2, 0, 1] = 10.0  # pred 2 (FN for 1, FP for 2)
    logits[0, 2, 1, 0] = 10.0  # pred 2 (TP for 2)
    logits[0, 1, 1, 1] = 10.0  # ignored!

    meter.update(logits, targets)
    res = meter.compute()
    # Class 0: TP=1, FP=0, FN=0 -> IoU=1.0, Dice=1.0
    # Class 1: TP=0, FP=0, FN=1 -> IoU=0.0, Dice=0.0
    # Class 2: TP=1, FP=1, FN=0 -> IoU=0.5, Dice=2/3
    assert abs(res["per_class_iou"]["bg"] - 1.0) < 1e-6
    assert abs(res["per_class_iou"]["tumor"] - 0.0) < 1e-6
    assert abs(res["per_class_iou"]["stroma"] - 0.5) < 1e-6
    assert abs(res["per_class_dice"]["stroma"] - (2.0 / 3.0)) < 1e-6
    assert abs(res["mIoU"] - 0.5) < 1e-6


def test_patient_split_and_end_to_end_training_smoke(tmp_path: Path) -> None:
    # Synthetic BCSS ROIs: 4 train/val patients + 1 official test TSS ('OL') patient
    raw_dir = tmp_path / "raw"
    (raw_dir / "rgbs_colorNormalized").mkdir(parents=True)
    (raw_dir / "masks").mkdir(parents=True)

    roi_names = [
        "TCGA-A1-0001-DX1_roi1",
        "TCGA-A1-0001-DX1_roi2",  # second ROI from same patient must stay in same split!
        "TCGA-A2-0002-DX1_roi1",
        "TCGA-BH-0003-DX1_roi1",
        "TCGA-C8-0004-DX1_roi1",
        "TCGA-OL-0005-DX1_roi1",  # official test TSS code
    ]
    rng = np.random.default_rng(42)
    for name in roi_names:
        rgb = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
        mask = rng.choice([0, 1, 2, 3, 4, 5, 19, 20, 10], size=(128, 128)).astype(np.uint8)
        Image.fromarray(rgb, mode="RGB").save(raw_dir / "rgbs_colorNormalized" / f"{name}.png")
        Image.fromarray(mask, mode="L").save(raw_dir / "masks" / f"{name}.png")

    patches_dir = tmp_path / "patches"
    manifest_path = prepare_dataset(
        raw_dir=raw_dir,
        out_dir=patches_dir,
        patch_size=64,
        stride=64,
        max_ignore_ratio=0.80,
        min_foreground_ratio=0.01,
    )

    split_patients = verify_zero_patient_leakage(manifest_path)
    assert "TCGA-OL-0005" in split_patients["test"]
    assert len(split_patients["train"]) >= 1
    assert len(split_patients["val"]) >= 1

    # Verify LUT remaps raw 19/20 -> 1 (tumor) and 10 -> 3 (lymphocytes) and 0 -> 255
    lut = build_bcss_5class_lut(255)
    assert lut[0] == 255 and lut[19] == 1 and lut[20] == 1 and lut[10] == 3 and lut[5] == 0

    # Verify both ROIs from TCGA-A1-0001 landed in the exact same split
    with open(manifest_path) as f:
        a1_splits = {r["split"] for r in csv.DictReader(f) if r["patient_id"] == "TCGA-A1-0001"}
    assert len(a1_splits) == 1

    cfg = {
        "experiment": {"name": "smoke", "seed": 42, "output_dir": str(tmp_path / "out")},
        "data": {
            "patches_dir": str(patches_dir),
            "manifest_path": str(manifest_path),
            "num_classes": 5,
            "ignore_index": 255,
            "class_names": ["Background/Other", "Tumor", "Stroma", "Lymphocytes", "Necrosis"],
        },
        "model": {"name": "unet", "in_channels": 3, "num_classes": 5, "base_channels": 8, "bilinear": True},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "grad_accum_steps": 2,
            "num_workers": 0,
            "learning_rate": 1e-3,
            "amp": False,
            "loss": {"ce_weight": 0.5, "dice_weight": 0.5},
            "save_visuals_count": 2,
        },
    }
    test_metrics = run_training(cfg)
    assert 0.0 <= float(test_metrics["mDice"]) <= 1.0
    assert (tmp_path / "out" / "unet_test_predictions.png").exists()
    assert (tmp_path / "out" / "checkpoints" / "unet_best.pt").exists()
    assert (tmp_path / "out" / "checkpoints" / "unet_last.pt").exists()

    # Verify --resume continues cleanly from epoch 1 -> epoch 2
    cfg["training"]["epochs"] = 2
    resumed_metrics = run_training(cfg, resume=True)
    assert 0.0 <= float(resumed_metrics["mDice"]) <= 1.0

    # Verify compare_models aggregates outputs into CSV + PNG
    csv_path, png_path = save_comparison_outputs(tmp_path / "out")
    assert csv_path.exists() and png_path.exists()
