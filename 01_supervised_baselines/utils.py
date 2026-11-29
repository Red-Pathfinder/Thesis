"""Shared utilities for deterministic seeding and 5-class BCSS qualitative visualization."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.bcss_dataset import IMAGENET_MEAN, IMAGENET_STD

# Distinct colorblind-friendly RGB palette for 5 classes + gray for ignore_index (255).
BCSS_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (240, 240, 240),  # Background / Other (off-white)
    1: (214, 39, 40),    # Tumor (red)
    2: (31, 119, 180),   # Stroma (blue)
    3: (44, 160, 44),    # Lymphocytes (green)
    4: (255, 191, 0),    # Necrosis (amber)
    255: (128, 128, 128),  # Ignore / outside ROI (gray)
}


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set Python/NumPy/PyTorch seeds; use cudnn.benchmark by default for T4 speed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def denormalize_image(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8 (H, W, 3) RGB array."""
    arr = img_tensor.detach().cpu().numpy()
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """Map (H, W) integer mask (0..4, 255) to an (H, W, 3) RGB visualization."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in BCSS_PALETTE.items():
        rgb[mask == cls_id] = color
    return rgb


def save_prediction_grid(
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    class_names: Sequence[str],
    out_path: Path,
) -> None:
    """Save side-by-side (Input | Ground Truth | Prediction) panels for supervisor inspection."""
    if not samples:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.8 * n), squeeze=False)
    titles = ["Input RGB Patch", "Ground Truth Mask", "Model Prediction"]

    for row, (img_t, gt_t, pred_t) in enumerate(samples):
        panels = [
            denormalize_image(img_t),
            mask_to_color(gt_t.detach().cpu().numpy()),
            mask_to_color(pred_t.detach().cpu().numpy()),
        ]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col], fontsize=12, fontweight="bold")

    legend_handles = [
        mpatches.Patch(
            color=np.array(BCSS_PALETTE[idx]) / 255.0,
            label=f"{idx}: {name}",
        )
        for idx, name in enumerate(class_names)
    ]
    legend_handles.append(
        mpatches.Patch(color=np.array(BCSS_PALETTE[255]) / 255.0, label="255: Ignore/ROI Edge")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=True,
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
