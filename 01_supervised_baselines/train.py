"""Training script for 5-class fully supervised BCSS segmentation models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_BASELINE_ROOT = Path(__file__).resolve().parent
if str(_BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BASELINE_ROOT))

from datasets.bcss_dataset import BCSSPatchDataset
from eval import evaluate_split, format_metrics_table
from losses_metrics import CombinedSegmentationLoss
from models import build_model_from_config
from utils import get_device, save_prediction_grid, set_seed


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: CombinedSegmentationLoss,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    grad_accum_steps: int = 1,
    grad_clip_norm: float | None = None,
) -> dict[str, float]:
    """Run one training epoch with optional gradient accumulation and return mean losses."""
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    steps = 0
    accum = max(1, grad_accum_steps)
    num_batches = len(loader)

    optimizer.zero_grad(set_to_none=True)
    for batch_idx, (images, masks) in enumerate(tqdm(loader, desc="Train", leave=False), start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss, loss_parts = criterion(logits, masks)
            scaled_loss = loss / accum

        if scaler is not None and use_amp:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_step = (batch_idx % accum == 0) or (batch_idx == num_batches)
        if is_step:
            if scaler is not None and use_amp:
                if grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss_parts["total"]
        total_ce += loss_parts["ce"]
        total_dice += loss_parts["dice"]
        steps += 1

    denom = max(1, steps)
    return {
        "loss": total_loss / denom,
        "ce_loss": total_ce / denom,
        "dice_loss": total_dice / denom,
    }


def run_training(
    cfg: dict,
    checkpoint_dir: Path | None = None,
    output_dir: Path | None = None,
    patches_dir: Path | None = None,
    manifest_path: Path | None = None,
    model_override: str | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    resume: bool = False,
) -> dict[str, object]:
    """Execute full train -> val checkpointing -> final unseen test evaluation."""
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = get_device()

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    model_name = model_override or model_cfg["name"]
    epochs = epochs_override or int(train_cfg["epochs"])
    batch_size = batch_size_override or int(train_cfg["batch_size"])
    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
    patches_root = patches_dir or Path(data_cfg["patches_dir"])
    manifest_file = manifest_path or Path(data_cfg["manifest_path"])

    raw_out_dir = Path(cfg["experiment"]["output_dir"])
    default_out_dir = raw_out_dir if raw_out_dir.is_absolute() else (_BASELINE_ROOT / raw_out_dir)
    out_dir = output_dir or default_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = checkpoint_dir or (out_dir / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = BCSSPatchDataset(patches_root, manifest_file, split="train", augment=True)
    val_ds = BCSSPatchDataset(patches_root, manifest_file, split="val", augment=False)
    test_ds = BCSSPatchDataset(patches_root, manifest_file, split="test", augment=False)

    num_workers = int(train_cfg.get("num_workers", 2))
    pin_mem = device.type == "cuda"
    persist = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
    )

    model = build_model_from_config(model_cfg, name_override=model_override).to(device)

    criterion = CombinedSegmentationLoss(
        num_classes=int(data_cfg["num_classes"]),
        ignore_index=int(data_cfg["ignore_index"]),
        ce_weight=float(train_cfg["loss"]["ce_weight"]),
        dice_weight=float(train_cfg["loss"]["dice_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    grad_clip_raw = train_cfg.get("grad_clip_norm")
    grad_clip_norm = float(grad_clip_raw) if grad_clip_raw is not None else None
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - warmup_epochs)
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history_rows: list[dict[str, object]] = []
    best_val_mdice = -1.0
    epochs_without_improve = 0
    patience = int(train_cfg.get("early_stopping_patience", 0))
    start_epoch = 1
    best_ckpt_path = ckpt_dir / f"{model_name}_best.pt"
    last_ckpt_path = ckpt_dir / f"{model_name}_last.pt"

    if resume and last_ckpt_path.exists():
        # weights_only=False needed because last.pt stores optimizer/scheduler state & history_rows.
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_val_mdice = float(ckpt.get("best_val_mDice", -1.0))
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        history_rows = list(ckpt.get("history_rows", []))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed {model_name} from {last_ckpt_path} at epoch {start_epoch}/{epochs} (best_val_mDice={best_val_mdice:.4f})")

    print(
        f"Training {model_name} on {device} | "
        f"patches: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )

    for epoch in range(start_epoch, epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            use_amp,
            grad_accum_steps=grad_accum_steps,
            grad_clip_norm=grad_clip_norm,
        )
        val_metrics, _ = evaluate_split(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=int(data_cfg["num_classes"]),
            class_names=data_cfg["class_names"],
            ignore_index=int(data_cfg["ignore_index"]),
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_stats["loss"], 5),
            "val_loss": round(float(val_metrics["loss"]), 5),
            "val_mIoU": round(float(val_metrics["mIoU"]), 5),
            "val_mDice": round(float(val_metrics["mDice"]), 5),
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Val Loss: {row['val_loss']:.4f} | "
            f"Val mIoU: {row['val_mIoU']:.4f} | "
            f"Val mDice: {row['val_mDice']:.4f}"
        )

        if float(val_metrics["mDice"]) > best_val_mdice + 1e-4:
            best_val_mdice = float(val_metrics["mDice"])
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "best_val_mDice": best_val_mdice,
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "best_val_mDice": best_val_mdice,
                "epochs_without_improve": epochs_without_improve,
                "history_rows": history_rows,
            },
            last_ckpt_path,
        )

        history_csv = out_dir / f"{model_name}_history.csv"
        with open(history_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        if patience > 0 and epochs_without_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no Val mDice improvement for {patience} epochs).")
            break

    # Evaluate the best checkpoint on the held-out hospital test split.
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, visuals = evaluate_split(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=int(data_cfg["num_classes"]),
        class_names=data_cfg["class_names"],
        ignore_index=int(data_cfg["ignore_index"]),
        max_visual_samples=int(train_cfg.get("save_visuals_count", 5)),
    )

    print(f"\n=== FINAL TEST EVALUATION ({model_name}, best val mDice={best_val_mdice:.4f}) ===")
    print(format_metrics_table(test_metrics))

    test_json = out_dir / f"{model_name}_test_metrics.json"
    with open(test_json, "w") as f:
        json.dump(test_metrics, f, indent=2)

    grid_path = out_dir / f"{model_name}_test_predictions.png"
    save_prediction_grid(visuals, data_cfg["class_names"], grid_path)
    print(f"Saved checkpoint -> {best_ckpt_path}\nSaved visual grid -> {grid_path}")
    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-class BCSS segmentation baseline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--patches-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from *_last.pt if present.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_training(
        cfg=cfg,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        patches_dir=args.patches_dir,
        manifest_path=args.manifest_path,
        model_override=args.model,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
