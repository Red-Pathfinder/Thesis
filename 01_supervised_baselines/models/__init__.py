"""Model registry for 01_supervised_baselines."""

from __future__ import annotations

import torch.nn as nn

from .deeplabv3 import DeepLabV3
from .resunet import ResUNet
from .swinunet import SwinUNet
from .transunet import TransUNet
from .unet import UNet

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "unet": UNet,
    "deeplabv3": DeepLabV3,
    "resunet": ResUNet,
    "swinunet": SwinUNet,
    "transunet": TransUNet,
}


def build_model(name: str, **kwargs: object) -> nn.Module:
    """Instantiate a registered pure PyTorch model."""
    key = name.lower().strip()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key](**kwargs)
    available = sorted(MODEL_REGISTRY.keys())
    raise ValueError(
        f"Unknown model '{name}'. Registered models: {available}. "
        "Add new models in models/<model>.py and register them in MODEL_REGISTRY."
    )


def build_model_from_config(
    model_cfg: dict[str, object],
    name_override: str | None = None,
) -> nn.Module:
    """Build a registered model directly from a YAML `model:` mapping."""
    params = dict(model_cfg)
    model_name = str(name_override or params.pop("name"))
    params.pop("name", None)
    return build_model(model_name, **params)


__all__ = [
    "DeepLabV3",
    "MODEL_REGISTRY",
    "ResUNet",
    "SwinUNet",
    "TransUNet",
    "UNet",
    "build_model",
    "build_model_from_config",
]
