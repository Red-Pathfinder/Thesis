"""PyTorch Dataset and pure-PyTorch/NumPy histopathology augmentations for BCSS patches."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def verify_zero_patient_leakage(manifest_path: Path) -> dict[str, set[str]]:
    """Assert that no patient_id appears in more than one split in patch_manifest.csv."""
    split_patients: dict[str, set[str]] = defaultdict(set)
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            split_patients[row["split"]].add(row["patient_id"])

    splits = list(split_patients.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_patients[s1] & split_patients[s2]
            if overlap:
                raise AssertionError(
                    f"Data leakage detected between '{s1}' and '{s2}': {sorted(overlap)}"
                )
    return dict(split_patients)


class BCSSPatchDataset(Dataset):
    """Loads 512x512 H&E RGB patches and 5-class segmentation masks from patch_manifest.csv."""

    def __init__(
        self,
        patches_dir: str | Path,
        manifest_path: str | Path,
        split: str = "train",
        augment: bool = False,
        verify_splits: bool = True,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        self.patches_dir = Path(patches_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.augment = augment

        if verify_splits:
            verify_zero_patient_leakage(self.manifest_path)

        with open(self.manifest_path, newline="") as f:
            self.records = [row for row in csv.DictReader(f) if row["split"] == split]

        if not self.records:
            raise RuntimeError(f"No records found for split='{split}' in {self.manifest_path}.")

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _augment_pair(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact dihedral D4 transforms (flips + 90-deg rotations) + mild RGB jitter."""
        if np.random.rand() < 0.5:
            img = np.fliplr(img)
            mask = np.fliplr(mask)
        if np.random.rand() < 0.5:
            img = np.flipud(img)
            mask = np.flipud(mask)
        k = int(np.random.randint(0, 4))
        if k > 0:
            img = np.rot90(img, k)
            mask = np.rot90(mask, k)

        # Subtle illumination/stain contrast jitter on RGB only (keeps integer mask untouched).
        if np.random.rand() < 0.5:
            alpha = float(np.random.uniform(0.90, 1.10))  # contrast
            beta = float(np.random.uniform(-10.0, 10.0))  # brightness
            img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img_path = self.patches_dir / rec["image_relpath"]
        mask_path = self.patches_dir / rec["mask_relpath"]

        img = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8, copy=True)
        mask = np.array(Image.open(mask_path), dtype=np.uint8, copy=True)

        if self.augment:
            img, mask = self._augment_pair(img, mask)

        # (H, W, 3) uint8 -> (3, H, W) float32 standardized
        img_f = img.astype(np.float32) / 255.0
        img_chw = np.transpose(img_f, (2, 0, 1))
        img_norm = (img_chw - IMAGENET_MEAN) / IMAGENET_STD

        return (
            torch.from_numpy(np.ascontiguousarray(img_norm)).float(),
            torch.from_numpy(np.ascontiguousarray(mask)).long(),
        )
