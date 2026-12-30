"""Shared Paper Sec. 3.1 base config for CRAG (exact DFA reproduction).

Paper Table 1 targets on CRAG (Non-gland / Gland, mean ± std over 3 seeds):
  - Base w/o FL : mDice 0.8423 | mIoU 0.7276 | Non-gland 0.8392 | Gland 0.8454
  - Base w/ FL  : mDice 0.8520 | mIoU 0.7422 | Non-gland 0.8487 | Gland 0.8553
  - CFFA        : mDice 0.8707 | mIoU 0.7711 | Non-gland 0.8643 | Gland 0.8771
  - HCFA        : mDice 0.8806 | mIoU 0.7868 | Non-gland 0.8712 | Gland 0.8901
  - DFA (Ours)  : mDice 0.8858 | mIoU 0.7951 | Non-gland 0.8774 | Gland 0.8942
"""

from copy import deepcopy

# Paper Fig. 2 CRAG training-set pixel frequencies (0 = ignored slot).
CRAG_PIXEL_FREQS = {
    0: 0.000,   # Ignored / outside ROI (unused for CRAG, kept 0.0)
    1: 0.460,   # Non-gland
    2: 0.540,   # Gland
}

PAPER_CRAG_TARGETS = {
    "crag_base_no_fl": {"mDice": 0.8423, "mIoU": 0.7276, "Non-gland": 0.8392, "Gland": 0.8454},
    "crag_base_fl":    {"mDice": 0.8520, "mIoU": 0.7422, "Non-gland": 0.8487, "Gland": 0.8553},
    "crag_cffa":       {"mDice": 0.8707, "mIoU": 0.7711, "Non-gland": 0.8643, "Gland": 0.8771},
    "crag_hcfa":       {"mDice": 0.8806, "mIoU": 0.7868, "Non-gland": 0.8712, "Gland": 0.8901},
    "crag_dfa":        {"mDice": 0.8858, "mIoU": 0.7951, "Non-gland": 0.8774, "Gland": 0.8942},
}


def make_crag_base_config(method_name: str) -> dict:
    """Return a fresh copy of the Paper Sec. 3.1 CRAG config dict."""
    return deepcopy({
        "method_name": method_name,
        "batch_size": 4,
        "accumulate_grad_batches": 1,
        "num_workers": 4,
        "out_dir": f"./outputs/{method_name}",
        "opt": {
            "num_epochs": 60,
            "learning_rate": 1e-4,
            "weight_decay": 1e-2,
            "precision": "32",
            "scheduler": "cosine",
            # Used only if --scheduler step (upstream repo schedule):
            "steps": [35 * 50, 35 * 55],
            "warmup_steps": 35,
        },
        "model": {
            "type": "vit_b",
            "checkpoint": "./checkpoints/sam_vit_b_01ec64.pth",
            "freeze": {
                "image_encoder": True,
                "prompt_encoder": True,
                "mask_decoder": False,
            },
            "prompt_dim": 256,
            "prompt_decoder": False,
            "dense_prompt_decoder": False,
            "extra_encoder": "hipt",
            "extra_type": "fusion",
            "extra_checkpoint": "./checkpoints/vit256_small_dino.pth",
        },
        "focal_attention": {
            "enabled": False,
            "gamma": 2.0,
            "learnable_bias": False,
            "delta_init_scale": 0.0,
            "use_prior_in_forward": False,
            "class_pixel_frequencies": dict(CRAG_PIXEL_FREQS),
        },
        "loss": {
            "focal_cof": 0.125,
            "dice_cof": 0.875,
            "ce_cof": 0.0,
            "iou_cof": 0.0,
            "delta_lr_multiplier": 100.0,
            "bias_l2_lambda": 1e-4,
        },
        "dataset": {
            "dataset_name": "crag",
            "dataset_root": "./data/CRAG",
            "dataset_csv_path": "./dataset_cfg/CRAG_cv.csv",
            "data_ext": ".png",
            "val_fold_id": 0,
            "num_classes": 3,
            "ignored_classes": None,
            "ignored_classes_metric": None,
            "image_hw": (1536, 1536),
            "feature_input": False,
            "dataset_mean": (0.485, 0.456, 0.406),
            "dataset_std": (0.229, 0.224, 0.225),
        },
        "class_names": {
            0: "Ignored",
            1: "Non-gland",
            2: "Gland",
        },
    })
