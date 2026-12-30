"""Baseline 3: CRAG CFFA (fixed b_c = gamma * log(1 - f_c), Eq. 2)."""

from box import Box
from configs.crag_common import CRAG_PIXEL_FREQS, make_crag_base_config

_cfg = make_crag_base_config("crag_cffa")
_cfg["model"]["extra_type"] = "focal_fusion"
_cfg["focal_attention"].update({
    "enabled": True,
    "gamma": 2.0,
    "learnable_bias": False,
    "delta_init_scale": 0.0,
    "use_prior_in_forward": False,
    "class_pixel_frequencies": dict(CRAG_PIXEL_FREQS),
})

cfg = Box(_cfg)
