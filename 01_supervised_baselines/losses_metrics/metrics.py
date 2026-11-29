"""Vectorized global confusion-matrix meter for mIoU and Dice (mDice & per-class).

Always accumulates TP, FP, FN globally across an entire split before computing IoU and Dice,
avoiding the batch-averaging bias of per-patch metrics.
"""

from __future__ import annotations

from typing import Sequence

import torch


class SegmentationMeter:
    """Accumulates a (C, C) confusion matrix across batches and computes IoU & Dice."""

    def __init__(
        self,
        num_classes: int = 5,
        class_names: Sequence[str] | None = None,
        ignore_index: int = 255,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = (
            list(class_names)
            if class_names is not None
            else [f"class_{i}" for i in range(num_classes)]
        )
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def reset(self) -> None:
        self.confusion_matrix.zero_()

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update confusion matrix from raw model logits (B, C, H, W) and targets (B, H, W)."""
        preds = torch.argmax(logits, dim=1)  # (B, H, W)
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not valid.any():
            return

        preds_flat = preds[valid].to(dtype=torch.int64, device="cpu")
        targets_flat = targets[valid].to(dtype=torch.int64, device="cpu")

        # Linear index = gt * C + pred -> bincount computes the full (C, C) histogram in one pass.
        indices = targets_flat * self.num_classes + preds_flat
        hist = torch.bincount(indices, minlength=self.num_classes * self.num_classes)
        self.confusion_matrix += hist.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, object]:
        """Compute per-class IoU/Dice and mean mIoU/mDice over all classes with support > 0."""
        cm = self.confusion_matrix.to(dtype=torch.float64)
        tp = torch.diag(cm)
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp

        union = tp + fp + fn
        dice_denom = 2.0 * tp + fp + fn

        per_class_iou: dict[str, float] = {}
        per_class_dice: dict[str, float] = {}
        valid_ious: list[float] = []
        valid_dices: list[float] = []

        for idx, name in enumerate(self.class_names):
            u = float(union[idx].item())
            d = float(dice_denom[idx].item())
            iou_val = float(tp[idx].item() / u) if u > 0 else float("nan")
            dice_val = float((2.0 * tp[idx].item()) / d) if d > 0 else float("nan")
            per_class_iou[name] = iou_val
            per_class_dice[name] = dice_val
            if u > 0:
                valid_ious.append(iou_val)
            if d > 0:
                valid_dices.append(dice_val)

        miou = sum(valid_ious) / len(valid_ious) if valid_ious else 0.0
        mdice = sum(valid_dices) / len(valid_dices) if valid_dices else 0.0

        return {
            "mIoU": miou,
            "mDice": mdice,
            "per_class_iou": per_class_iou,
            "per_class_dice": per_class_dice,
        }
