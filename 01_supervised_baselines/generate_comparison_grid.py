"""Generate clean side-by-side qualitative comparison PNG across trained BCSS checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

_BASELINE_ROOT = Path(__file__).resolve().parent
if str(_BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BASELINE_ROOT))

from datasets.bcss_dataset import BCSSPatchDataset
from models import build_model_from_config
from utils import (
    get_device,
    save_multi_model_comparison_grid,
    save_prediction_grid,
    select_representative_indices,
)


def parse_model_spec(spec: str) -> tuple[str, Path, Path, Path | None]:
    """Parse 'Label|config.yaml|checkpoint.pt[|individual_out.png]'."""
    parts = spec.split("|")
    if len(parts) not in (3, 4):
        raise ValueError(
            f"Expected 'Label|config.yaml|checkpoint.pt[|individual_out.png]', got: {spec}"
        )
    indiv_out = Path(parts[3]) if len(parts) == 4 and parts[3] else None
    return parts[0], Path(parts[1]), Path(parts[2]), indiv_out


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render side-by-side multi-model predictions on clean multi-class test patches."
    )
    parser.add_argument("--patches-dir", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=_BASELINE_ROOT / "outputs" / "qualitative_model_comparison.png",
    )
    parser.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Repeatable: 'DisplayLabel|config.yaml|checkpoint.pt[|individual_out.png]'",
    )
    args = parser.parse_args()

    device = get_device()
    dataset = BCSSPatchDataset(
        args.patches_dir, args.manifest_path, split=args.split, augment=False
    )
    selected_indices = select_representative_indices(dataset.records, n=args.num_samples)

    images: list[torch.Tensor] = []
    gt_masks: list[torch.Tensor] = []
    row_labels: list[str] = []
    for idx in selected_indices:
        img_t, mask_t = dataset[idx]
        rec = dataset.records[idx]
        images.append(img_t)
        gt_masks.append(mask_t)
        row_labels.append(f"{rec['patient_id']}\n(y={rec['y']}, x={rec['x']})")
        print(
            f"Selected [{idx}] {rec['patch_id']} | "
            f"ign={rec['ignore_ratio']} c0={rec['c0_ratio']} c1={rec['c1_ratio']} "
            f"c2={rec['c2_ratio']} c3={rec['c3_ratio']} c4={rec['c4_ratio']}"
        )

    batch_x = torch.stack(images, dim=0).to(device)
    preds_by_model: dict[str, list[torch.Tensor]] = {}
    class_names = ["Background/Other", "Tumor", "Stroma", "Lymphocytes", "Necrosis"]

    for spec in args.model_spec:
        label, cfg_path, ckpt_path, indiv_out = parse_model_spec(spec)
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        class_names = cfg["data"]["class_names"]

        model = build_model_from_config(cfg["model"]).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.eval()

        logits = model(batch_x)
        preds = [p.cpu() for p in torch.argmax(logits, dim=1)]
        preds_by_model[label] = preds

        if indiv_out is not None:
            samples = list(zip(images, gt_masks, preds))
            save_prediction_grid(samples, class_names, indiv_out, row_labels=row_labels)
            print(f"Updated individual grid -> {indiv_out}")

    save_multi_model_comparison_grid(
        images=images,
        gt_masks=gt_masks,
        preds_by_model=preds_by_model,
        class_names=class_names,
        out_path=args.out,
        row_labels=row_labels,
    )
    print(f"Saved multi-model comparison grid -> {args.out}")


if __name__ == "__main__":
    main()
