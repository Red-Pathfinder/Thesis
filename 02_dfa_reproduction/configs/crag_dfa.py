"""Method 5: CRAG DFA (single-stage learnable b_c = delta_c, Eq. 4-7).

Paper Sec. 3.1 exact hyperparameters:
  gamma = 2.0, beta (delta_init_scale) = 0.8, use_prior_in_forward = False,
  lambda = 1e-4, delta_lr_multiplier = 100.0 (eta_b = 1e-2).
"""

from box import Box
from configs.crag_common import CRAG_PIXEL_FREQS, make_crag_base_config

_cfg = make_crag_base_config("crag_dfa")
_cfg["model"]["extra_type"] = "focal_fusion"
_cfg["focal_attention"].update({
    "enabled": True,
    "gamma": 2.0,
    "learnable_bias": True,
    "delta_init_scale": 0.8,
    "use_prior_in_forward": False,
    "class_pixel_frequencies": dict(CRAG_PIXEL_FREQS),
})
_cfg["loss"].update({
    "focal_cof": 0.125,
    "dice_cof": 0.875,
    "ce_cof": 0.0,
    "iou_cof": 0.0,
    "delta_lr_multiplier": 100.0,
    "bias_l2_lambda": 1e-4,
})

cfg = Box(_cfg)
