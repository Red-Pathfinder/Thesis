"""Pure PyTorch U-Net (Ronneberger et al., 2015) for 5-class BCSS segmentation.

Shape contract across all forward passes:
    Input image batch : (B, 3, H, W)  float32, normalized RGB patch
    Output logits     : (B, num_classes, H, W)  raw unnormalized scores (Softmax applied in loss/eval)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks preserving spatial size (H, W)."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        # bias=False before BatchNorm2d because BN's shift parameter (beta) absorbs any conv bias.
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Encoder stage: halves (H, W) via 2x2 MaxPool, then extracts features with DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """Decoder stage: upsamples deep features, concatenates encoder skip connection, refines via DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, mid_channels=in_channels // 2)
        else:
            # Transposed conv halves channel count before concatenation with the skip tensor.
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_deep = self.up(x_deep)

        # Pad if input dimensions are not divisible by 16 so skip concatenation always aligns.
        diff_y = x_skip.size(2) - x_deep.size(2)
        diff_x = x_skip.size(3) - x_deep.size(3)
        if diff_y != 0 or diff_x != 0:
            x_deep = F.pad(
                x_deep,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )

        # Concatenate along channel axis: (B, C_skip + C_deep, H, W).
        x = torch.cat([x_skip, x_deep], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1x1 pixel-wise projection head mapping decoder features to class logits."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class UNet(nn.Module):
    """Standard 4-level Encoder-Decoder U-Net for multi-class semantic segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        c = base_channels
        factor = 2 if bilinear else 1

        # Encoder (Contracting Path)
        self.inc = DoubleConv(in_channels, c)               # -> (B, c, H, W)
        self.down1 = Down(c, c * 2)                         # -> (B, 2c, H/2, W/2)
        self.down2 = Down(c * 2, c * 4)                     # -> (B, 4c, H/4, W/4)
        self.down3 = Down(c * 4, c * 8)                     # -> (B, 8c, H/8, W/8)
        self.down4 = Down(c * 8, (c * 16) // factor)        # -> (B, 16c/factor, H/16, W/16)

        # Decoder (Expanding Path)
        self.up1 = Up(c * 16, (c * 8) // factor, bilinear)  # -> (B, 8c/factor, H/8, W/8)
        self.up2 = Up(c * 8, (c * 4) // factor, bilinear)   # -> (B, 4c/factor, H/4, W/4)
        self.up3 = Up(c * 4, (c * 2) // factor, bilinear)   # -> (B, 2c/factor, H/2, W/2)
        self.up4 = Up(c * 2, c, bilinear)                   # -> (B, c, H, W)

        # Segmentation Head: 1x1 conv producing 5 class logits (Softmax applied in loss/inference).
        self.outc = OutConv(c, num_classes)                 # -> (B, num_classes, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
