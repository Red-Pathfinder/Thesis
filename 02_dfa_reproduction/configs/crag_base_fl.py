"""Baseline 2: CRAG Base w/ Focal Loss (SAM-Path default, no attention bias)."""

from box import Box
from configs.crag_common import make_crag_base_config

_cfg = make_crag_base_config("crag_base_fl")
_cfg["model"]["extra_type"] = "fusion"
_cfg["focal_attention"]["enabled"] = False
_cfg["loss"]["focal_cof"] = 0.125
_cfg["loss"]["dice_cof"] = 0.875
_cfg["loss"]["ce_cof"] = 0.0
_cfg["loss"]["iou_cof"] = 0.0

cfg = Box(_cfg)
