"""Evaluation pipeline computing global mIoU, mDice, per-class metrics, and visual grids."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running both as a script from repo root or from inside 01_supervised_baselines/.
_BASELINE_ROOT = Path(__file__).resolve().parent
if str(_BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BASELINE_ROOT))

from datasets.bcss_dataset import BCSSPatchDataset
from losses_metrics import CombinedSegmentationLoss, SegmentationMeter
from models import build_model_from_config
from utils import get_device, save_prediction_grid, select_representative_indices, set_seed


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedSegmentationLoss,
    device: torch.device,
    num_classes: int,
    class_names: Sequence[str],
    ignore_index: int = 255,
    max_visual_samples: int = 0,
) -> tuple[dict[str, object], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Run full-split evaluation accumulating global confusion matrix and representative visual panels."""
    model.eval()
    meter = SegmentationMeter(
        num_classes=num_classes,
        class_names=class_names,
        ignore_index=ignore_index,
    )

    # Pick clean zero-ignore multi-class interior patches instead of raw indices 0..4
    target_order: list[int] = []
    target_set: set[int] = set()
    if max_visual_samples > 0:
        ds = getattr(loader, "dataset", None)
        records = getattr(ds, "records", None) if ds is not None else None
        if records:
            target_order = select_representative_indices(records, n=max_visual_samples)
            target_set = set(target_order)

    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    num_batches = 0
    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    fallback_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    seen = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        _, loss_parts = criterion(logits, masks)
        meter.update(logits, masks)

        total_loss += loss_parts["total"]
        total_ce += loss_parts["ce"]
        total_dice += loss_parts["dice"]
        num_batches += 1

        bs = images.size(0)
        if target_set:
            batch_hits = [i for i in range(bs) if (seen + i) in target_set]
            if batch_hits:
                preds = torch.argmax(logits, dim=1)
                for i in batch_hits:
                    captured[seen + i] = (images[i].cpu(), masks[i].cpu(), preds[i].cpu())
        elif len(fallback_samples) < max_visual_samples:
            preds = torch.argmax(logits, dim=1)
            for i in range(bs):
                if len(fallback_samples) >= max_visual_samples:
                    break
                fallback_samples.append((images[i].cpu(), masks[i].cpu(), preds[i].cpu()))
        seen += bs

    visual_samples = (
        [captured[idx] for idx in target_order if idx in captured]
        if target_order
        else fallback_samples
    )

    metrics = meter.compute()
    denom = max(1, num_batches)
    metrics["loss"] = total_loss / denom
    metrics["ce_loss"] = total_ce / denom
    metrics["dice_loss"] = total_dice / denom
    return metrics, visual_samples


def format_metrics_table(metrics: dict[str, object]) -> str:
    """Render a concise terminal summary of mIoU, mDice, and per-class Dice/IoU."""
    lines = [
        f"Loss: {metrics['loss']:.4f} (CE={metrics['ce_loss']:.4f}, Dice={metrics['dice_loss']:.4f}) | "
        f"mIoU: {metrics['mIoU']:.4f} | mDice: {metrics['mDice']:.4f}",
        f"{'Class':<20} {'Dice':>10} {'IoU':>10}",
        "-" * 42,
    ]
    per_dice = metrics["per_class_dice"]
    per_iou = metrics["per_class_iou"]
    for name in per_dice:
        lines.append(f"{name:<20} {per_dice[name]:>10.4f} {per_iou[name]:>10.4f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained BCSS segmentation checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--patches-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = get_device()

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    patches_dir = args.patches_dir or Path(data_cfg["patches_dir"])
    manifest_path = args.manifest_path or Path(data_cfg["manifest_path"])
    raw_out_dir = Path(cfg["experiment"]["output_dir"])
    default_out_dir = raw_out_dir if raw_out_dir.is_absolute() else (_BASELINE_ROOT / raw_out_dir)
    out_dir = args.output_dir or default_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = BCSSPatchDataset(patches_dir, manifest_path, split=args.split, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 2)),
        pin_memory=device.type == "cuda",
    )

    model = build_model_from_config(model_cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)

    criterion = CombinedSegmentationLoss(
        num_classes=int(data_cfg["num_classes"]),
        ignore_index=int(data_cfg["ignore_index"]),
        ce_weight=float(train_cfg["loss"]["ce_weight"]),
        dice_weight=float(train_cfg["loss"]["dice_weight"]),
    )

    metrics, visuals = evaluate_split(
        model=model,
        loader=tqdm(loader, desc=f"Evaluating {args.split}"),
        criterion=criterion,
        device=device,
        num_classes=int(data_cfg["num_classes"]),
        class_names=data_cfg["class_names"],
        ignore_index=int(data_cfg["ignore_index"]),
        max_visual_samples=int(train_cfg.get("save_visuals_count", 5)),
    )

    print(f"\n=== {args.split.upper()} RESULTS ({model_cfg['name']}) ===")
    print(format_metrics_table(metrics))

    metrics_file = out_dir / f"{args.split}_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    grid_file = out_dir / f"{args.split}_predictions.png"
    save_prediction_grid(visuals, data_cfg["class_names"], grid_file)
    print(f"Saved metrics -> {metrics_file} and visual grid -> {grid_file}")


if __name__ == "__main__":
    main()
