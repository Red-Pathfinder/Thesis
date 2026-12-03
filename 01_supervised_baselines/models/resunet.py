"""Pure PyTorch 4-level ResUNet for 5-class BCSS segmentation (outputs raw logits)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Two 3x3 conv-bn-relu layers with a residual skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResDown(nn.Module):
    """Halve spatial resolution with 2x2 maxpool, then apply ResBlock."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            ResBlock(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class ResUp(nn.Module):
    """Upsample decoder features, pad for odd sizes, concat skip, then ResBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = ResBlock(
                in_channels,
                out_channels,
                mid_channels=in_channels // 2,
                dropout=dropout,
            )
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ResBlock(in_channels, out_channels, dropout=dropout)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_deep = self.up(x_deep)

        diff_y = x_skip.size(2) - x_deep.size(2)
        diff_x = x_skip.size(3) - x_deep.size(3)
        if diff_y != 0 or diff_x != 0:
            x_deep = F.pad(
                x_deep,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )

        x = torch.cat([x_skip, x_deep], dim=1)
        return self.conv(x)


class ResUNet(nn.Module):
    """4-level Residual U-Net: (B, 3, H, W) -> (B, num_classes, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        bilinear: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        c = base_channels
        factor = 2 if bilinear else 1

        self.inc = ResBlock(in_channels, c, dropout=0.0)
        self.down1 = ResDown(c, c * 2, dropout=0.0)
        self.down2 = ResDown(c * 2, c * 4, dropout=dropout * 0.5)
        self.down3 = ResDown(c * 4, c * 8, dropout=dropout)
        self.down4 = ResDown(c * 8, (c * 16) // factor, dropout=dropout)

        self.up1 = ResUp(c * 16, (c * 8) // factor, bilinear=bilinear, dropout=dropout)
        self.up2 = ResUp(c * 8, (c * 4) // factor, bilinear=bilinear, dropout=dropout * 0.5)
        self.up3 = ResUp(c * 4, (c * 2) // factor, bilinear=bilinear, dropout=0.0)
        self.up4 = ResUp(c * 2, c, bilinear=bilinear, dropout=0.0)

        self.outc = nn.Conv2d(c, num_classes, kernel_size=1)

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


if __name__ == "__main__":
    net = ResUNet(in_channels=3, num_classes=5, base_channels=64, bilinear=True, dropout=0.1)
    sample = torch.randn(2, 3, 512, 512)
    out = net(sample)
    params = sum(p.numel() for p in net.parameters())
    print(f"ResUNet output: {tuple(out.shape)} | params: {params:,}")
