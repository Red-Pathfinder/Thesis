"""Loss functions for multi-class semantic segmentation with ignore_index support.

Mathematical motivation:
- Cross-Entropy optimizes calibrated per-pixel class probabilities.
- Soft Dice directly optimizes region overlap (F1/Dice), preventing dominant classes
  (Tumor, Stroma) from drowning out rare classes (Lymphocytes, Necrosis).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss computed over Softmax probabilities."""

    def __init__(
        self,
        num_classes: int = 5,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute 1 - mean Soft Dice across present classes.

        Args:
            logits: (B, C, H, W) raw model logits.
            targets: (B, H, W) integer ground-truth masks in [0, C-1] or ignore_index.
        """
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)
        valid_mask = targets != self.ignore_index  # (B, H, W)

        if not valid_mask.any():
            return logits.sum() * 0.0

        # Clamp ignored pixels to 0 before one_hot, then zero them out via valid_mask.
        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets.long(), num_classes=self.num_classes)  # (B, H, W, C)
        one_hot = one_hot.permute(0, 3, 1, 2).to(dtype=probs.dtype)  # (B, C, H, W)

        valid_mask_4d = valid_mask.unsqueeze(1).to(dtype=probs.dtype)  # (B, 1, H, W)
        probs = probs * valid_mask_4d
        one_hot = one_hot * valid_mask_4d

        # Sum over batch & spatial dims per class -> (C,)
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)

        # Evaluate only classes that appear in GT or prediction to avoid artificial 1.0 inflation.
        present = cardinality > 0
        if not present.any():
            return logits.sum() * 0.0

        dice_per_class = (2.0 * intersection[present] + self.smooth) / (
            cardinality[present] + self.smooth
        )
        return 1.0 - dice_per_class.mean()


class CombinedSegmentationLoss(nn.Module):
    """Weighted sum of Cross-Entropy Loss and Soft Dice Loss."""

    def __init__(
        self,
        num_classes: int = 5,
        ignore_index: int = 255,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        loss_ce = self.ce(logits, targets.long())
        loss_dice = self.dice(logits, targets)
        total = self.ce_weight * loss_ce + self.dice_weight * loss_dice
        return total, {
            "total": float(total.detach().item()),
            "ce": float(loss_ce.detach().item()),
            "dice": float(loss_dice.detach().item()),
        }
