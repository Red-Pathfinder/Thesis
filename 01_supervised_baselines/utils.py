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


def select_representative_indices(records: Sequence[dict[str, str]], n: int = 5) -> list[int]:
    """Pick n clean interior patches (ignore_ratio==0) from distinct patients covering all 5 classes."""
    if not records or n <= 0:
        return []
    n = min(n, len(records))

    # Prefer zero-ignore interior tiles so angled ROI borders stay out of visual figures
    clean_idxs = [i for i, r in enumerate(records) if float(r.get("ignore_ratio", 0.0)) == 0.0]
    pool = clean_idxs if len(clean_idxs) >= n else sorted(
        range(len(records)), key=lambda i: float(records[i].get("ignore_ratio", 0.0))
    )

    cls_keys = [f"c{c}_ratio" for c in range(5)]

    def class_vec(idx: int) -> list[float]:
        return [float(records[idx].get(k, 0.0)) for k in cls_keys]

    def diversity_score(vec: list[float]) -> float:
        # Reward patches with multiple balanced tissue classes (especially rare ones)
        present = sum(1 for v in vec if v >= 0.04)
        entropy = -sum(v * np.log(v + 1e-9) for v in vec if v > 0.0)
        return present * 2.0 + float(entropy)

    selected: list[int] = []
    used_patients: set[str] = set()
    covered_classes: set[int] = set()

    # Greedy selection: maximize new class coverage first, then multi-class richness, distinct patients
    for _ in range(n):
        best_idx: int | None = None
        best_key: tuple[int, int, float, int] | None = None
        for idx in pool:
            if idx in selected:
                continue
            vec = class_vec(idx)
            pid = str(records[idx].get("patient_id", idx))
            new_patient = 1 if pid not in used_patients else 0
            new_classes = sum(1 for c, v in enumerate(vec) if v >= 0.05 and c not in covered_classes)
            score = diversity_score(vec)
            key = (new_patient, new_classes, score, -idx)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            break
        selected.append(best_idx)
        used_patients.add(str(records[best_idx].get("patient_id", best_idx)))
        for c, v in enumerate(class_vec(best_idx)):
            if v >= 0.05:
                covered_classes.add(c)

    return selected


def save_prediction_grid(
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    class_names: Sequence[str],
    out_path: Path,
    row_labels: Sequence[str] | None = None,
) -> None:
    """Save side-by-side (Input | Ground Truth | Prediction) panels."""
    if not samples:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.8 * n), squeeze=False)
    titles = ["Input RGB Patch", "Ground Truth Mask", "Model Prediction"]
    has_ignore = any(bool((gt_t == 255).any()) for _, gt_t, _ in samples)

    for row, (img_t, gt_t, pred_t) in enumerate(samples):
        panels = [
            denormalize_image(img_t),
            mask_to_color(gt_t.detach().cpu().numpy()),
            mask_to_color(pred_t.detach().cpu().numpy()),
        ]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=12, fontweight="bold")
            if col == 0 and row_labels is not None and row < len(row_labels):
                ax.set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

    legend_handles = [
        mpatches.Patch(
            color=np.array(BCSS_PALETTE[idx]) / 255.0,
            label=f"{idx}: {name}",
        )
        for idx, name in enumerate(class_names)
    ]
    if has_ignore:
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


def save_multi_model_comparison_grid(
    images: list[torch.Tensor],
    gt_masks: list[torch.Tensor],
    preds_by_model: dict[str, list[torch.Tensor]],
    class_names: Sequence[str],
    out_path: Path,
    row_labels: Sequence[str] | None = None,
) -> None:
    """Save side-by-side Input | GT | Model1 | Model2 | ... comparison figure."""
    if not images or not preds_by_model:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_names = list(preds_by_model.keys())
    n_rows = len(images)
    n_cols = 2 + len(model_names)
    titles = ["Input RGB", "Ground Truth"] + model_names
    has_ignore = any(bool((gt == 255).any()) for gt in gt_masks)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows), squeeze=False)
    for row in range(n_rows):
        panels = [
            denormalize_image(images[row]),
            mask_to_color(gt_masks[row].detach().cpu().numpy()),
        ] + [mask_to_color(preds_by_model[m][row].detach().cpu().numpy()) for m in model_names]

        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=12, fontweight="bold")
            if col == 0 and row_labels is not None and row < len(row_labels):
                ax.set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

    legend_handles = [
        mpatches.Patch(color=np.array(BCSS_PALETTE[idx]) / 255.0, label=f"{idx}: {name}")
        for idx, name in enumerate(class_names)
    ]
    if has_ignore:
        legend_handles.append(
            mpatches.Patch(color=np.array(BCSS_PALETTE[255]) / 255.0, label="255: Ignore/ROI Edge")
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=True,
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
