"""Prepare 5-class BCSS patches with strict patient-level train/val/test isolation.

Reads raw 0.25 MPP BCSS ROIs (`rgbs_colorNormalized/` and `masks/`), remaps the 22 raw
Amgad et al. (2019) pixel codes into 5 semantic classes + ignore_index=255, tiles each ROI
into fixed-size patches, and outputs `patch_manifest.csv` enforcing zero patient leakage.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

# Allow large histopathology ROI PNGs (up to ~10k x 10k) without PIL DecompressionBombError.
Image.MAX_IMAGE_PIXELS = None

DEFAULT_TEST_TSS_CODES = ("OL", "LL", "E2", "EW", "GM", "S3")

# Vectorized 256-entry lookup table mapping raw BCSS codes (0..21) -> 5 classes + 255 ignore.
# Class 0: Background / Other (5,6,8,9,12,13,14,16,17,18,21)
# Class 1: Tumor (1 tumor, 19 angioinvasion, 20 dcis)
# Class 2: Stroma (2 stroma)
# Class 3: Lymphocytes / Inflammatory (3 lymphocytic_infiltrate, 10 plasma_cells, 11 other_immune_infiltrate)
# Class 4: Necrosis (4 necrosis_or_debris)
# 255: Ignore (0 outside_roi, 7 exclude, 15 undetermined)
def build_bcss_5class_lut(ignore_index: int = 255) -> np.ndarray:
    lut = np.full(256, ignore_index, dtype=np.uint8)
    # Background / Other non-target tissues
    for raw_id in (5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21):
        lut[raw_id] = 0
    # Tumor epithelium (+ DCIS & angioinvasion per BCSS 5-class convention)
    for raw_id in (1, 19, 20):
        lut[raw_id] = 1
    # Stroma
    lut[2] = 2
    # Lymphocytes / Inflammatory infiltrate
    for raw_id in (3, 10, 11):
        lut[raw_id] = 3
    # Necrosis or debris
    lut[4] = 4
    return lut


def parse_tcga_patient_and_tss(filename: str) -> tuple[str, str]:
    """Extract TCGA patient barcode (`TCGA-XX-YYYY`) and TSS code (`XX`) from ROI filename."""
    parts = Path(filename).name.split("-")
    if len(parts) < 3 or parts[0] != "TCGA":
        raise ValueError(f"Unexpected BCSS filename format (expected TCGA-XX-YYYY-...): {filename}")
    patient_id = "-".join(parts[:3])
    tss_code = parts[1]
    return patient_id, tss_code


def assign_patient_splits(
    patient_ids: list[str],
    test_tss_codes: tuple[str, ...] = DEFAULT_TEST_TSS_CODES,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically assign every unique patient_id to exactly one split: train/val/test."""
    unique_patients = sorted(set(patient_ids))
    test_tss_set = set(test_tss_codes)

    test_patients = [p for p in unique_patients if p.split("-")[1] in test_tss_set]
    trainval_patients = [p for p in unique_patients if p.split("-")[1] not in test_tss_set]

    # Fallback if a small synthetic/subset dataset lacks the official test TSS codes.
    rng = random.Random(seed)
    if not test_patients and len(unique_patients) >= 3:
        shuffled = unique_patients.copy()
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * 0.15))
        test_patients = sorted(shuffled[:n_test])
        trainval_patients = sorted(shuffled[n_test:])

    shuffled_tv = trainval_patients.copy()
    rng.shuffle(shuffled_tv)
    n_val = max(1, round(len(shuffled_tv) * val_fraction)) if len(shuffled_tv) >= 2 else 0
    val_patients = sorted(shuffled_tv[:n_val])
    train_patients = sorted(shuffled_tv[n_val:])

    # Hard invariant: zero patient overlap across any split.
    s_train, s_val, s_test = set(train_patients), set(val_patients), set(test_patients)
    assert s_train.isdisjoint(s_val), "Patient leakage between train and val!"
    assert s_train.isdisjoint(s_test), "Patient leakage between train and test!"
    assert s_val.isdisjoint(s_test), "Patient leakage between val and test!"

    mapping: dict[str, str] = {}
    for p in train_patients:
        mapping[p] = "train"
    for p in val_patients:
        mapping[p] = "val"
    for p in test_patients:
        mapping[p] = "test"
    return mapping


def compute_tile_coords(length: int, patch_size: int, stride: int) -> list[int]:
    """Generate tile start offsets covering [0, length), snapping final tile to the edge."""
    if length <= patch_size:
        return [0]
    coords = list(range(0, length - patch_size + 1, stride))
    if coords[-1] != length - patch_size:
        coords.append(length - patch_size)
    return coords


def pad_to_min_size(
    img_arr: np.ndarray,
    mask_arr: np.ndarray,
    patch_size: int,
    ignore_index: int = 255,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad image (white 255) and mask (ignore_index) if ROI is smaller than patch_size."""
    h, w = mask_arr.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h == 0 and pad_w == 0:
        return img_arr, mask_arr
    img_padded = np.pad(img_arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=255)
    mask_padded = np.pad(mask_arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=ignore_index)
    return img_padded, mask_padded


def find_roi_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    """Locate matching (rgb_path, mask_path) pairs inside raw_dir."""
    img_dir = raw_dir / "rgbs_colorNormalized"
    if not img_dir.exists():
        img_dir = raw_dir / "images"
    mask_dir = raw_dir / "masks"

    if not img_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(
            f"Expected 'rgbs_colorNormalized/' (or 'images/') and 'masks/' inside {raw_dir}."
        )

    mask_by_stem = {p.stem: p for p in sorted(mask_dir.glob("*.png"))}
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(img_dir.glob("*.png")):
        if img_path.stem in mask_by_stem:
            pairs.append((img_path, mask_by_stem[img_path.stem]))
    if not pairs:
        raise RuntimeError(f"No matching PNG image/mask pairs found in {raw_dir}.")
    return pairs


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    patch_size: int = 512,
    stride: int = 512,
    max_ignore_ratio: float = 0.50,
    min_foreground_ratio: float = 0.02,
    test_tss_codes: tuple[str, ...] = DEFAULT_TEST_TSS_CODES,
    val_patient_fraction: float = 0.20,
    seed: int = 42,
    ignore_index: int = 255,
) -> Path:
    """Tile BCSS ROIs into 5-class patches and write patch_manifest.csv."""
    pairs = find_roi_pairs(raw_dir)
    patient_ids = [parse_tcga_patient_and_tss(img_p.name)[0] for img_p, _ in pairs]
    patient_to_split = assign_patient_splits(
        patient_ids,
        test_tss_codes=test_tss_codes,
        val_fraction=val_patient_fraction,
        seed=seed,
    )

    lut = build_bcss_5class_lut(ignore_index=ignore_index)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "masks" / split).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "patch_manifest.csv"
    fieldnames = [
        "patch_id",
        "split",
        "patient_id",
        "tss_code",
        "roi_name",
        "x",
        "y",
        "image_relpath",
        "mask_relpath",
        "ignore_ratio",
        "c0_ratio",
        "c1_ratio",
        "c2_ratio",
        "c3_ratio",
        "c4_ratio",
    ]

    rows: list[dict[str, object]] = []
    split_counts: dict[str, int] = defaultdict(int)

    for img_path, mask_path in tqdm(pairs, desc="Tiling BCSS ROIs"):
        patient_id, tss_code = parse_tcga_patient_and_tss(img_path.name)
        split = patient_to_split[patient_id]
        roi_stem = img_path.stem

        img_arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[..., 0]
        mapped_mask = lut[raw_mask]

        img_arr, mapped_mask = pad_to_min_size(img_arr, mapped_mask, patch_size, ignore_index)
        h, w = mapped_mask.shape
        ys = compute_tile_coords(h, patch_size, stride)
        xs = compute_tile_coords(w, patch_size, stride)

        total_pixels = float(patch_size * patch_size)
        for y in ys:
            for x in xs:
                mask_patch = mapped_mask[y : y + patch_size, x : x + patch_size]
                ignore_ratio = float(np.sum(mask_patch == ignore_index)) / total_pixels
                if ignore_ratio > max_ignore_ratio:
                    continue

                # Foreground = classes 1..4 (Tumor, Stroma, Lymphocytes, Necrosis)
                fg_ratio = float(np.sum((mask_patch >= 1) & (mask_patch <= 4))) / total_pixels
                if fg_ratio < min_foreground_ratio:
                    continue

                img_patch = img_arr[y : y + patch_size, x : x + patch_size]
                patch_id = f"{roi_stem}__y{y}_x{x}"
                img_rel = f"images/{split}/{patch_id}.png"
                mask_rel = f"masks/{split}/{patch_id}.png"

                Image.fromarray(img_patch).save(out_dir / img_rel)
                Image.fromarray(mask_patch).save(out_dir / mask_rel)

                class_ratios = [
                    float(np.sum(mask_patch == cls_id)) / total_pixels for cls_id in range(5)
                ]
                rows.append(
                    {
                        "patch_id": patch_id,
                        "split": split,
                        "patient_id": patient_id,
                        "tss_code": tss_code,
                        "roi_name": roi_stem,
                        "x": x,
                        "y": y,
                        "image_relpath": img_rel,
                        "mask_relpath": mask_rel,
                        "ignore_ratio": round(ignore_ratio, 4),
                        "c0_ratio": round(class_ratios[0], 4),
                        "c1_ratio": round(class_ratios[1], 4),
                        "c2_ratio": round(class_ratios[2], 4),
                        "c3_ratio": round(class_ratios[3], 4),
                        "c4_ratio": round(class_ratios[4], 4),
                    }
                )
                split_counts[split] += 1

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Prepared {len(rows)} patches across {len(set(patient_ids))} patients -> {manifest_path}\n"
        f"Split counts: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile and split BCSS dataset at patient level.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    args = parser.parse_args()

    cfg = {}
    if args.config is not None:
        with open(args.config) as f:
            cfg = yaml.safe_load(f).get("data", {})

    raw_dir = args.raw_dir or Path(cfg.get("raw_dir", "/content/data/bcss_raw"))
    out_dir = args.out_dir or Path(cfg.get("patches_dir", "/content/data/bcss_patches_512"))
    patch_size = args.patch_size or int(cfg.get("patch_size", 512))
    stride = args.stride or int(cfg.get("stride", 512))

    prepare_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        patch_size=patch_size,
        stride=stride,
        max_ignore_ratio=float(cfg.get("max_ignore_ratio", 0.50)),
        min_foreground_ratio=float(cfg.get("min_foreground_ratio", 0.02)),
        test_tss_codes=tuple(cfg.get("test_tss_codes", DEFAULT_TEST_TSS_CODES)),
        val_patient_fraction=float(cfg.get("val_patient_fraction", 0.20)),
        ignore_index=int(cfg.get("ignore_index", 255)),
    )


if __name__ == "__main__":
    main()
