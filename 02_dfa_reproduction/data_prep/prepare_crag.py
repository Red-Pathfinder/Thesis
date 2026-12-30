"""Prepare and audit the CRAG dataset for exact SAM-Path / DFA reproduction.

Supports two input layouts (auto-detected):
  - Mode A (SAM-Path preprocessed): <src>/img/*.png and <src>/mask/*.png matching CRAG_cv.csv.
  - Mode B (Raw Warwick CRAG): <src>/train/{Images,Annotation*} and <src>/valid/{Images,Annotation*}.

Outputs a canonical dataset_root with:
  - <out>/img/<img_id>.png
  - <out>/mask/<img_id>.png   (uint8 binary: 0 = Non-gland, 1 = Gland)
  - <out>/crag_audit.json     (split counts, leak check, empirical pixel frequencies)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "dataset_cfg" / "CRAG_cv.csv"
EXPECTED_SPLIT_COUNTS = {"train": 138, "val": 35, "test": 40}
PAPER_FREQS = {"non_gland": 0.460, "gland": 0.540}


def verify_crag_csv(csv_path: Path, val_fold_id: int = 0) -> Tuple[pd.DataFrame, Dict[str, list]]:
    """Verify CRAG_cv.csv fold counts and zero overlap across splits."""
    df = pd.read_csv(csv_path)
    if not {"img_id", "fold"}.issubset(df.columns):
        raise ValueError(f"Expected columns 'img_id' and 'fold' in {csv_path}, got {list(df.columns)}")
    if df["img_id"].duplicated().any():
        dups = df.loc[df["img_id"].duplicated(), "img_id"].tolist()[:5]
        raise ValueError(f"Duplicate img_id entries in {csv_path}: {dups}")

    train_ids = df[(df["fold"] > 0) & (df["fold"] != val_fold_id)]["img_id"].tolist()
    val_ids = df[df["fold"] == val_fold_id]["img_id"].tolist()
    test_ids = df[df["fold"] < 0]["img_id"].tolist()

    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Data leakage detected between CRAG train/val/test splits!")

    counts = {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected CRAG split counts {counts}; expected {EXPECTED_SPLIT_COUNTS}")

    return df, {"train": train_ids, "val": val_ids, "test": test_ids}


def _find_subdir(parent: Path, candidates: Tuple[str, ...]) -> Path:
    for name in candidates:
        p = parent / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"None of {candidates} found inside {parent}")


def _copy_or_link_img(src: Path, dst: Path) -> None:
    if dst.exists() and dst.resolve() == src.resolve():
        return
    if src.suffix.lower() == ".png":
        shutil.copy2(src, dst)
    else:
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image: {src}")
        cv2.imwrite(str(dst), img)


def _write_binary_mask(src: Path, dst: Path) -> Tuple[int, int]:
    """Read raw mask (binary or instance IDs) and write uint8 {0, 1} PNG."""
    mask = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Failed to read mask: {src}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    unique_vals = np.unique(mask)
    binary = (mask > 0).astype(np.uint8)
    raw_max = int(unique_vals.max()) if unique_vals.size > 0 else 0
    if dst.exists() and dst.resolve() == src.resolve() and raw_max <= 1:
        return int(raw_max), int(unique_vals.size)
    cv2.imwrite(str(dst), binary)
    return int(raw_max), int(unique_vals.size)


def _detect_mode(src_dir: Path) -> str:
    if (src_dir / "img").is_dir() and (src_dir / "mask").is_dir():
        return "preprocessed"
    if (src_dir / "train").is_dir() and (
        (src_dir / "valid").is_dir() or (src_dir / "test").is_dir() or (src_dir / "val").is_dir()
    ):
        return "warwick_raw"
    # Check one directory level deeper (common after unzipping).
    subdirs = [d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith("__")]
    if len(subdirs) == 1:
        return _detect_mode(subdirs[0])
    raise FileNotFoundError(
        f"Could not detect CRAG layout in {src_dir}. Expected either "
        "img/+mask/ (SAM-Path) or train/+(test|valid)/ (Warwick CRAG)."
    )


def _resolve_root(src_dir: Path) -> Path:
    if (src_dir / "img").is_dir() and (src_dir / "mask").is_dir():
        return src_dir
    if (src_dir / "train").is_dir() and (
        (src_dir / "valid").is_dir() or (src_dir / "test").is_dir() or (src_dir / "val").is_dir()
    ):
        return src_dir
    subdirs = [d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith("__")]
    if len(subdirs) == 1:
        return _resolve_root(subdirs[0])
    return src_dir


def _find_by_stem(folder: Path, stem: str) -> Path:
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        cand = folder / f"{stem}{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing file for '{stem}' in {folder}")


def prepare_crag(
    src_dir: Path,
    out_dir: Path,
    csv_path: Path = DEFAULT_CSV,
    val_fold_id: int = 0,
    audit_only: bool = False,
) -> Dict:
    """Prepare CRAG into canonical img/+mask/ layout and audit splits + frequencies."""
    df, split_ids = verify_crag_csv(csv_path, val_fold_id=val_fold_id)
    src_root = _resolve_root(src_dir)
    mode = _detect_mode(src_root)

    out_img_dir = out_dir / "img"
    out_mask_dir = out_dir / "mask"

    if audit_only:
        if mode != "preprocessed":
            raise ValueError("--audit-only requires preprocessed img/+mask/ layout.")
        out_img_dir = src_root / "img"
        out_mask_dir = src_root / "mask"
    else:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)

    raw_max_seen = 0
    binarized_count = 0

    if mode == "preprocessed" and not audit_only:
        for img_id in df["img_id"]:
            src_img = _find_by_stem(src_root / "img", img_id)
            src_mask = _find_by_stem(src_root / "mask", img_id)
            _copy_or_link_img(src_img, out_img_dir / f"{img_id}.png")
            rmax, _ = _write_binary_mask(src_mask, out_mask_dir / f"{img_id}.png")
            if rmax > 1:
                binarized_count += 1
            raw_max_seen = max(raw_max_seen, rmax)
    elif mode == "warwick_raw":
        eval_split_dir = _find_subdir(src_root, ("test", "valid", "val"))
        mask_candidates = (
            "Annotations", "Annotation", "Annotation_png",
            "annotations", "annotation", "Masks", "masks", "mask",
        )
        train_img_dir = _find_subdir(src_root / "train", ("Images", "images", "img"))
        train_mask_dir = _find_subdir(src_root / "train", mask_candidates)
        eval_img_dir = _find_subdir(eval_split_dir, ("Images", "images", "img"))
        eval_mask_dir = _find_subdir(eval_split_dir, mask_candidates)
        for img_id in df["img_id"]:
            if img_id.startswith("train_"):
                src_img = _find_by_stem(train_img_dir, img_id)
                src_mask = _find_by_stem(train_mask_dir, img_id)
            elif img_id.startswith("test_"):
                src_img = _find_by_stem(eval_img_dir, img_id)
                src_mask = _find_by_stem(eval_mask_dir, img_id)
            else:
                raise ValueError(f"Unexpected CRAG img_id prefix: {img_id}")
            _copy_or_link_img(src_img, out_img_dir / f"{img_id}.png")
            rmax, _ = _write_binary_mask(src_mask, out_mask_dir / f"{img_id}.png")
            if rmax > 1:
                binarized_count += 1
            raw_max_seen = max(raw_max_seen, rmax)

    # Audit every file and compute empirical training-set pixel frequencies.
    non_gland_px = 0
    gland_px = 0
    mask_values_seen = set()
    train_set = set(split_ids["train"])

    for img_id in df["img_id"]:
        img_p = out_img_dir / f"{img_id}.png"
        mask_p = out_mask_dir / f"{img_id}.png"
        if not img_p.exists():
            raise FileNotFoundError(f"Missing prepared image: {img_p}")
        if not mask_p.exists():
            raise FileNotFoundError(f"Missing prepared mask: {mask_p}")
        m = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
        if m is None:
            raise ValueError(f"Unreadable mask: {mask_p}")
        if m.ndim == 3:
            m = m[..., 0]
        mask_values_seen.update(int(v) for v in np.unique(m).tolist())
        if img_id in train_set:
            binary = (m > 0)
            gland_px += int(binary.sum())
            non_gland_px += int((~binary).sum())

    total_px = non_gland_px + gland_px
    freq_non_gland = non_gland_px / total_px if total_px > 0 else 0.0
    freq_gland = gland_px / total_px if total_px > 0 else 0.0

    audit = {
        "source_dir": str(src_root),
        "mode": mode,
        "output_dir": str(src_root if audit_only else out_dir),
        "csv_path": str(csv_path),
        "total_images": int(len(df)),
        "split_counts": {k: len(v) for k, v in split_ids.items()},
        "raw_max_mask_value_seen": int(raw_max_seen),
        "masks_binarized_from_instances": int(binarized_count),
        "prepared_mask_unique_values": sorted(mask_values_seen),
        "train_pixel_counts": {
            "non_gland": int(non_gland_px),
            "gland": int(gland_px),
            "total": int(total_px),
        },
        "train_pixel_frequencies": {
            "non_gland": round(freq_non_gland, 6),
            "gland": round(freq_gland, 6),
        },
        "paper_fig2_frequencies": PAPER_FREQS,
    }

    audit_path = (src_root if audit_only else out_dir) / "crag_audit.json"
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)

    print(f"[CRAG Audit] Mode={mode} | Total={len(df)} | Splits={audit['split_counts']}")
    print(f"[CRAG Audit] Prepared mask unique values: {audit['prepared_mask_unique_values']}")
    if binarized_count > 0:
        print(f"[CRAG Audit] Binarized {binarized_count} instance masks (max raw ID={raw_max_seen}).")
    print(
        f"[CRAG Audit] Train pixel freq -> Non-gland: {freq_non_gland:.4f} (paper 0.460) | "
        f"Gland: {freq_gland:.4f} (paper 0.540)"
    )
    print(f"[CRAG Audit] Wrote {audit_path}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit CRAG for DFA reproduction.")
    parser.add_argument("--src-dir", type=Path, required=True, help="Raw or SAM-Path CRAG root directory.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output canonical dataset_root.")
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV, help="Path to CRAG_cv.csv.")
    parser.add_argument("--val-fold-id", type=int, default=0)
    parser.add_argument("--audit-only", action="store_true", help="Only audit an existing img/+mask/ dir.")
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.src_dir
    prepare_crag(
        src_dir=args.src_dir,
        out_dir=out_dir,
        csv_path=args.csv_path,
        val_fold_id=args.val_fold_id,
        audit_only=args.audit_only,
    )


if __name__ == "__main__":
    main()
