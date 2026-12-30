"""Baseline 4: CRAG HCFA (two-stage fixed b_c = gamma * log(1 - p_c), Eq. 3).

Default p_c values below come from Paper Table 1 Base w/ FL normalized Dice
(0.8487 / (0.8487 + 0.8553) = 0.4981, 0.8553 / (0.8487 + 0.8553) = 0.5019).
Pass --hcfa-from-metrics <crag_base_fl_val_metrics.json> to train_crag.py to
compute p_c directly from your own reproduced Stage-1 Base w/ FL validation Dice.
"""

from box import Box
from configs.crag_common import make_crag_base_config

_cfg = make_crag_base_config("crag_hcfa")
_cfg["model"]["extra_type"] = "focal_fusion"
_cfg["focal_attention"].update({
    "enabled": True,
    "gamma": 2.0,
    "learnable_bias": False,
    "delta_init_scale": 0.0,
    "use_prior_in_forward": False,
    "class_pixel_frequencies": {
        0: 0.0000,   # Ignored
        1: 0.4981,   # Normalized Non-gland Dice p_1 (placeholder until --hcfa-from-metrics)
        2: 0.5019,   # Normalized Gland Dice p_2
    },
})

cfg = Box(_cfg)
