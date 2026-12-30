"""Clean CRAG dataset and LightningDataModule for SAM-Path / DFA reproduction.

Fixes two upstream issues in lakmali240/DFA-Imbalance:
  1. Uses standard ImageMaskDataset semantics (0=Non-gland, 1=Gland shifted +1 to
     1=Non-gland, 2=Gland with 0 reserved for ignored), NOT the buggy hardcoded
     BCSSImageMaskDataset BDSA grayscale remapper.
  2. Guards optional jpeg4py import so PNG workflows never fail without libturbojpeg.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

try:
    import jpeg4py
except ImportError:
    jpeg4py = None

SUB_FOLDER_IMAGE = "img"
SUB_FOLDER_MASK = "mask"


def read_rgb_img(path: Path) -> np.ndarray:
    p = str(path)
    if jpeg4py is not None and p.lower().endswith((".jpg", ".jpeg")):
        try:
            return jpeg4py.JPEG(p).decode()
        except Exception:
            pass
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    p = str(path)
    mask = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {p}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask


def get_crag_augmentations(image_hw: Tuple[int, int] = (1536, 1536)) -> Tuple[A.Compose, A.Compose]:
    """Albumentations 1.x & 2.x compatible train/eval transforms matching SAM-Path / DFA."""
    H, W = image_hw
    rrc_params = inspect.signature(A.RandomResizedCrop.__init__).parameters
    if "size" in rrc_params:
        rrc = A.RandomResizedCrop(size=(H, W), scale=(0.08, 1.0), p=1.0)
    else:
        rrc = A.RandomResizedCrop(H, W, scale=(0.08, 1.0), p=1.0)

    train_ops = [rrc]
    if hasattr(A, "Flip"):
        train_ops.append(A.Flip(p=0.75))
    else:
        train_ops.extend([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)])
    train_ops.extend([
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    ])

    transform_train = A.Compose(train_ops)
    transform_eval = A.Compose([A.Resize(height=H, width=W)])
    return transform_train, transform_eval


class CRAGImageMaskDataset(Dataset):
    """CRAG dataset returning (image[3,H,W], mask[H,W]) with labels {1: Non-gland, 2: Gland}."""

    def __init__(
        self,
        dataset_root: str,
        dataset_csv_path: str,
        data_type: str,
        val_fold_id: int = 0,
        augmentation: Optional[A.Compose] = None,
        data_ext: str = ".png",
        dataset_mean: Sequence[float] = (0.485, 0.456, 0.406),
        dataset_std: Sequence[float] = (0.229, 0.224, 0.225),
        ignored_classes=None,
    ) -> None:
        super().__init__()
        if data_type not in ("train", "val", "test"):
            raise ValueError(f"Unsupported data_type '{data_type}'; expected train/val/test.")

        self.dataset_root = Path(dataset_root)
        self.dataset_csv_path = Path(dataset_csv_path)
        self.data_type = data_type
        self.val_fold_id = val_fold_id
        self.data_ext = data_ext
        self.augmentation = augmentation
        self.ignored_classes = ignored_classes

        df = pd.read_csv(self.dataset_csv_path, header=0)
        if data_type == "val":
            self.img_list = df[df["fold"] == val_fold_id].reset_index(drop=True)
        elif data_type == "test":
            self.img_list = df[df["fold"] < 0].reset_index(drop=True)
        else:
            self.img_list = df[(df["fold"] > 0) & (df["fold"] != val_fold_id)].reset_index(drop=True)

        self.tensor_transforms = A.Compose([
            A.Normalize(mean=tuple(dataset_mean), std=tuple(dataset_std)),
            ToTensorV2(),
        ])

    def __len__(self) -> int:
        return len(self.img_list)

    def _binarize_and_shift(self, mask: np.ndarray) -> np.ndarray:
        """Defensively binarize raw instance masks and shift +1 (0=ignored, 1=Non-gland, 2=Gland)."""
        if self.ignored_classes is None:
            binary = (mask > 0).astype(np.uint8)
            return binary + 1

        mapped = mask.astype(np.uint8).copy()
        ignored = self.ignored_classes if isinstance(self.ignored_classes, (list, tuple)) else [self.ignored_classes]
        for cls in ignored:
            if cls != 0:
                mapped[mapped == cls] = 0
        return mapped

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id = str(self.img_list.iloc[idx]["img_id"])
        img_path = self.dataset_root / SUB_FOLDER_IMAGE / f"{img_id}{self.data_ext}"
        mask_path = self.dataset_root / SUB_FOLDER_MASK / f"{img_id}.png"

        image = read_rgb_img(img_path)
        mask = read_mask(mask_path)

        # Normalize to binary {0, 1} before geometric augmentation so Resize/Crop stays clean.
        if self.ignored_classes is None:
            mask = (mask > 0).astype(np.uint8)

        if self.augmentation is not None:
            transformed = self.augmentation(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]

        mask = self._binarize_and_shift(mask)
        tensor_out = self.tensor_transforms(image=image, mask=mask)
        return tensor_out["image"], tensor_out["mask"].long()


class CRAGDataModule(LightningDataModule):
    """LightningDataModule keeping val and test strictly separated."""

    def __init__(
        self,
        common_cfg: dict,
        image_hw: Tuple[int, int] = (1536, 1536),
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.common_cfg = dict(common_cfg)
        self.image_hw = tuple(image_hw)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.transform_train, self.transform_eval = get_crag_augmentations(self.image_hw)
        self.dataset_train = CRAGImageMaskDataset(
            **self.common_cfg, data_type="train", augmentation=self.transform_train
        )
        self.dataset_val = CRAGImageMaskDataset(
            **self.common_cfg, data_type="val", augmentation=self.transform_eval
        )
        self.dataset_test = CRAGImageMaskDataset(
            **self.common_cfg, data_type="test", augmentation=self.transform_eval
        )

    def _loader(self, ds: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.dataset_train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.dataset_val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.dataset_test, shuffle=False)
