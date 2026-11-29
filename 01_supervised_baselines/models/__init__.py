"""Model registry for 01_supervised_baselines."""

from __future__ import annotations

import torch.nn as nn

from .unet import UNet


def build_model(
    name: str,
    in_channels: int = 3,
    num_classes: int = 5,
    base_channels: int = 64,
    bilinear: bool = True,
) -> nn.Module:
    """Instantiate a pure PyTorch segmentation model by name."""
    key = name.lower().strip()
    if key == "unet":
        return UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            bilinear=bilinear,
        )
    raise ValueError(
        f"Unknown model '{name}'. Currently implemented: ['unet']. "
        "Upcoming: transunet, unet++, resunet, swinunet, deeplabv3."
    )


__all__ = ["UNet", "build_model"]
