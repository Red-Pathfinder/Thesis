"""Pure PyTorch DeepLabV3 (Chen et al., 2017) with Multi-Grid Dilated ResNet Backbone and ASPP.

Architecture overview:
    1. Multi-grid Dilated ResNet-34 backbone preserving spatial resolution at output_stride 16 (or 8).
    2. Atrous Spatial Pyramid Pooling (ASPP): 1x1 conv + 3 atrous 3x3 branches + global image pooling.
    3. Segmentation head: 3x3 refinement -> 1x1 class projection -> bilinear upsample to (H, W).

Shape contract:
    Input image batch : (B, 3, H, W)
    Output logits     : (B, num_classes, H, W)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Standard two-3x3-conv Residual Block with configurable stride and atrous dilation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ASPPConv(nn.Module):
    """Single 3x3 atrous convolution branch in ASPP."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ASPPPooling(nn.Module):
    """Image-level global context branch safe for batch_size=1 in training mode."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        # BatchNorm2d raises ValueError on (1, C, 1, 1) during training; fall back to running stats.
        if self.training and x.size(0) == 1:
            was_training = self.pool[2].training
            self.pool[2].eval()
            pooled = self.pool(x)
            self.pool[2].train(was_training)
        else:
            pooled = self.pool(x)
        return F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling aggregating multi-scale context."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        atrous_rates: tuple[int, int, int] = (6, 12, 18),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        branches: list[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        for rate in atrous_rates:
            branches.append(ASPPConv(in_channels, out_channels, dilation=rate))
        branches.append(ASPPPooling(in_channels, out_channels))
        self.branches = nn.ModuleList(branches)

        self.project = nn.Sequential(
            nn.Conv2d(len(branches) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        return self.project(torch.cat(feats, dim=1))


class DeepLabV3(nn.Module):
    """Pure PyTorch DeepLabV3 with Dilated ResNet-34 backbone and ASPP segmentation head."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        aspp_channels: int = 256,
        output_stride: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if output_stride not in (8, 16):
            raise ValueError(f"output_stride must be 8 or 16, got {output_stride}")

        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Stage 1 & 2: standard strides (output at H/4 and H/8)
        self.layer1 = self._make_stage(c, c, num_blocks=3, stride=1, dilations=(1, 1, 1))
        self.layer2 = self._make_stage(c, c * 2, num_blocks=4, stride=2, dilations=(1, 1, 1, 1))

        # Stage 3 & 4: dilated convolutions replace downsampling to preserve spatial resolution
        if output_stride == 16:
            s3_stride, s3_dil = 2, (1,) * 6
            s4_dil = (2, 4, 8)  # Multi-grid [1, 2, 4] * base_dilation 2
            aspp_rates = (6, 12, 18)
        else:  # output_stride == 8
            s3_stride, s3_dil = 1, (2,) * 6
            s4_dil = (4, 8, 16)  # Multi-grid [1, 2, 4] * base_dilation 4
            aspp_rates = (12, 24, 36)

        self.layer3 = self._make_stage(c * 2, c * 4, num_blocks=6, stride=s3_stride, dilations=s3_dil)
        self.layer4 = self._make_stage(c * 4, c * 8, num_blocks=3, stride=1, dilations=s4_dil)

        self.aspp = ASPP(
            in_channels=c * 8,
            out_channels=aspp_channels,
            atrous_rates=aspp_rates,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(aspp_channels, aspp_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(aspp_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(aspp_channels, num_classes, kernel_size=1),
        )

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
        dilations: tuple[int, ...],
    ) -> nn.Sequential:
        blocks = [ResidualBlock(in_channels, out_channels, stride=stride, dilation=dilations[0])]
        for i in range(1, num_blocks):
            blocks.append(ResidualBlock(out_channels, out_channels, stride=1, dilation=dilations[i]))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        feat = self.stem(x)
        feat = self.layer1(feat)
        feat = self.layer2(feat)
        feat = self.layer3(feat)
        feat = self.layer4(feat)
        feat = self.aspp(feat)
        logits_low = self.classifier(feat)
        return F.interpolate(logits_low, size=input_hw, mode="bilinear", align_corners=False)
