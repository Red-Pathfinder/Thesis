"""Model registry for 01_supervised_baselines."""

from __future__ import annotations

import torch.nn as nn

from .unet import UNet

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "unet": UNet,
}


def build_model(
    name: str,
    in_channels: int = 3,
    num_classes: int = 5,
    base_channels: int = 64,
    bilinear: bool = True,
    **kwargs: object,
) -> nn.Module:
    """Instantiate a pure PyTorch segmentation model by name from MODEL_REGISTRY."""
    key = name.lower().strip()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key](
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            bilinear=bilinear,
            **kwargs,
        )
    available = sorted(MODEL_REGISTRY.keys())
    raise ValueError(
        f"Unknown model '{name}'. Registered models: {available}. "
        "Add new models in models/<model>.py and register them in MODEL_REGISTRY."
    )


__all__ = ["MODEL_REGISTRY", "UNet", "build_model"]
