"""Exact per-class confusion-matrix evaluation and visualization for CRAG DFA runs.

Can be imported by train_crag.py or invoked standalone:
  python eval_crag.py --config crag_dfa --checkpoint <best.ckpt> --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from configs.crag_common import PAPER_CRAG_TARGETS
from pl_module_sam_seg import ConfusionMatrixAccumulator


def _denormalize(img_tensor: torch.Tensor, mean, std) -> np.ndarray:
    img = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    return np.clip(img, 0.0, 1.0)


def _save_prediction_grid(samples: List[dict], out_path: Path, class_names: Dict[int, str]) -> None:
    if not samples:
        return
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.3 * n))
    if n == 1:
        axes = axes[None, :]

    # Distinct high-contrast colors: 0=black (ignored), 1=slate (Non-gland), 2=emerald (Gland)
    cmap = np.array([[0, 0, 0], [45, 55, 72], [16, 185, 129]], dtype=np.uint8)
    for i, s in enumerate(samples):
        axes[i, 0].imshow(s["img"])
        axes[i, 0].set_title(f"Image #{s['idx']}")
        axes[i, 1].imshow(cmap[np.clip(s["gt"], 0, 2)])
        axes[i, 1].set_title(f"Ground Truth ({class_names.get(2, 'Gland')}=green)")
        axes[i, 2].imshow(cmap[np.clip(s["pred"], 0, 2)])
        axes[i, 2].set_title(f"Prediction (Dice={s['sample_dice']:.3f})")
        for j in range(3):
            axes[i, j].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bias_trajectory(bias_csv: Path, out_path: Path) -> None:
    if not bias_csv.exists():
        return
    rows = []
    with open(bias_csv) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    if not rows:
        return

    epochs = [r["epoch"] for r in rows]
    delta_keys = [k for k in rows[0].keys() if k.startswith("delta_") and "Ignored" not in k]
    if not delta_keys:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for k in delta_keys:
        label = k.replace("delta_", "")
        ax.plot(epochs, [r[k] for r in rows], marker="o", markersize=2.5, linewidth=1.8, label=label)
    ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Learned bias $\delta_c$")
    ax.set_title("DFA Attention Bias Trajectory (CRAG)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_model(
    model,
    dataloader,
    device: torch.device,
    num_classes: int = 3,
    class_names: Optional[Dict[int, str]] = None,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    out_dir: Optional[Path] = None,
    split: str = "test",
    method_name: str = "",
    seed: Optional[int] = None,
    save_grid: bool = True,
    max_grid_samples: int = 6,
) -> dict:
    """Evaluate a SAM-Path/DFA model with exact global confusion-matrix metrics."""
    class_names = class_names or {0: "Ignored", 1: "Non-gland", 2: "Gland"}
    model.eval()
    model.to(device)
    cm = ConfusionMatrixAccumulator(num_classes=num_classes, class_names=class_names)
    grid_samples: List[dict] = []
    seen = 0

    for images, gt_masks in tqdm(dataloader, desc=f"Evaluating [{split}]"):
        images = images.to(device)
        gt_masks = gt_masks.to(device)
        out_of_range = gt_masks >= num_classes
        if out_of_range.any():
            gt_masks = gt_masks.clone()
            gt_masks[out_of_range] = 0
        ignored = (gt_masks == 0)

        pred_list, _ = model(images)
        pred_logits = torch.stack(pred_list, dim=0)
        preds = torch.argmax(pred_logits[:, 1:, ...], dim=1) + 1
        preds = preds.masked_fill(ignored, 0)
        cm.update(preds, gt_masks)

        if save_grid and len(grid_samples) < max_grid_samples:
            for b in range(images.shape[0]):
                if len(grid_samples) >= max_grid_samples:
                    break
                p_b = preds[b].cpu().numpy()
                g_b = gt_masks[b].cpu().numpy()
                tp = np.sum((p_b == 2) & (g_b == 2))
                fp = np.sum((p_b == 2) & (g_b != 2) & (g_b > 0))
                fn = np.sum((p_b != 2) & (g_b == 2))
                sd = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
                grid_samples.append({
                    "idx": seen + b,
                    "img": _denormalize(images[b], mean, std),
                    "gt": g_b,
                    "pred": p_b,
                    "sample_dice": float(sd),
                })
        seen += images.shape[0]

    metrics = cm.compute()
    result = {
        "method": method_name,
        "split": split,
        "seed": seed,
        "num_samples": seen,
        "mDice": round(metrics["mDice"], 6),
        "mIoU": round(metrics["mIoU"], 6),
        "per_class": {},
    }
    for cls in range(1, num_classes):
        cname = class_names.get(cls, f"Class{cls}")
        result["per_class"][cname] = {
            "dice": round(metrics[f"dice_{cname}"], 6),
            "iou": round(metrics[f"iou_{cname}"], 6),
            "precision": round(metrics[f"precision_{cname}"], 6),
            "recall": round(metrics[f"recall_{cname}"], 6),
        }

    # Attach learned bias vector if DFA decoder is active.
    decoder = getattr(getattr(model, "model", None), "mask_decoder", None)
    if decoder is not None and hasattr(decoder, "get_bias_decomposition"):
        decomp = decoder.get_bias_decomposition()
        result["bias"] = {
            k: [round(float(x), 6) for x in v.tolist()] if v is not None else None
            for k, v in decomp.items()
        }

    if method_name in PAPER_CRAG_TARGETS and split == "test":
        target = PAPER_CRAG_TARGETS[method_name]
        result["paper_target"] = target
        result["delta_vs_paper"] = {
            "mDice": round(result["mDice"] - target["mDice"], 6),
            "mIoU": round(result["mIoU"] - target["mIoU"], 6),
            "Non-gland": round(result["per_class"]["Non-gland"]["dice"] - target["Non-gland"], 6),
            "Gland": round(result["per_class"]["Gland"]["dice"] - target["Gland"], 6),
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{split}_metrics.json"
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        if save_grid:
            _save_prediction_grid(grid_samples, out_dir / f"{split}_predictions.png", class_names)
        if split == "test":
            plot_bias_trajectory(out_dir / "bias_history.csv", out_dir / "bias_trajectory.png")

    return result


def print_comparison(result: dict) -> None:
    print(
        f"\n[{result['method']} | {result['split']} | seed={result['seed']}] "
        f"mDice={result['mDice']:.4f} | mIoU={result['mIoU']:.4f} | "
        f"Non-gland Dice={result['per_class']['Non-gland']['dice']:.4f} | "
        f"Gland Dice={result['per_class']['Gland']['dice']:.4f}"
    )
    if "paper_target" in result:
        t = result["paper_target"]
        d = result["delta_vs_paper"]
        print(
            f"  Paper Table 1: mDice={t['mDice']:.4f} ({d['mDice']:+.4f}) | "
            f"mIoU={t['mIoU']:.4f} ({d['mIoU']:+.4f}) | "
            f"Non-gland={t['Non-gland']:.4f} ({d['Non-gland']:+.4f}) | "
            f"Gland={t['Gland']:.4f} ({d['Gland']:+.4f})"
        )


def main() -> None:
    from train_crag import build_model, load_config
    from datasets.crag_dataset import CRAGDataModule
    from pl_module_sam_seg import SamSegCRAG

    parser = argparse.ArgumentParser(description="Standalone CRAG DFA evaluator.")
    parser.add_argument("--config", required=True, help="e.g. crag_dfa or configs.crag_dfa")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sam-ckpt", type=Path, required=True)
    parser.add_argument("--hipt-ckpt", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.dataset.dataset_root = str(args.dataset_root)
    cfg.model.checkpoint = str(args.sam_ckpt)
    cfg.model.extra_checkpoint = str(args.hipt_ckpt)

    sam_model = build_model(cfg)
    pl_mod = SamSegCRAG.load_from_checkpoint(str(args.checkpoint), cfg=cfg, sam_model=sam_model, strict=False)
    dm = CRAGDataModule(
        common_cfg={
            "dataset_root": cfg.dataset.dataset_root,
            "dataset_csv_path": cfg.dataset.dataset_csv_path,
            "val_fold_id": cfg.dataset.val_fold_id,
            "data_ext": cfg.dataset.data_ext,
            "dataset_mean": cfg.dataset.dataset_mean,
            "dataset_std": cfg.dataset.dataset_std,
            "ignored_classes": cfg.dataset.ignored_classes,
        },
        image_hw=tuple(cfg.dataset.image_hw),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    loader = dm.val_dataloader() if args.split == "val" else dm.test_dataloader()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = evaluate_model(
        pl_mod.model, loader, device,
        num_classes=cfg.dataset.num_classes,
        class_names=dict(cfg.class_names),
        mean=cfg.dataset.dataset_mean,
        std=cfg.dataset.dataset_std,
        out_dir=args.out_dir,
        split=args.split,
        method_name=cfg.method_name,
    )
    print_comparison(res)


if __name__ == "__main__":
    main()
