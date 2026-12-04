"""Pure PyTorch TransUNet: ResNet skip encoder + ViT bottleneck + U-Net decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .deeplabv3 import ResidualBlock
from .unet import OutConv, Up


class TransUNet(nn.Module):
    """Hybrid CNN-Transformer U-Net: (B, 3, H, W) -> (B, num_classes, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        embed_dim: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        base_grid_size: int = 32,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels

        # CNN encoder producing 4 skip resolutions: H, H/2, H/4, H/8
        self.enc1 = nn.Sequential(
            ResidualBlock(in_channels, c, stride=1),
            ResidualBlock(c, c, stride=1),
        )
        self.enc2 = nn.Sequential(
            ResidualBlock(c, c * 2, stride=2),
            ResidualBlock(c * 2, c * 2, stride=1),
        )
        self.enc3 = nn.Sequential(
            ResidualBlock(c * 2, c * 4, stride=2),
            ResidualBlock(c * 4, c * 4, stride=1),
        )
        self.enc4 = nn.Sequential(
            ResidualBlock(c * 4, c * 8, stride=2),
            ResidualBlock(c * 8, c * 8, stride=1),
        )

        # Downsample H/8 -> H/16 and project into ViT token dim
        self.patch_embed = nn.Conv2d(c * 8, embed_dim, kernel_size=2, stride=2, bias=False)
        self.embed_norm = nn.LayerNorm(embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, base_grid_size, base_grid_size))
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_norm = nn.LayerNorm(embed_dim)

        # Map ViT tokens back to CNN bottleneck channels at H/16
        self.bottleneck_proj = nn.Sequential(
            nn.Conv2d(embed_dim, c * 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c * 8),
            nn.ReLU(inplace=True),
        )

        # U-Net skip decoder (bilinear=True matches Up's skip+deep channel expectation)
        if not bilinear:
            raise ValueError("TransUNet decoder uses bilinear=True to match CNN skip channels.")
        self.up1 = Up(c * 16, c * 4, bilinear=True)  # (B, 4c, H/8, W/8)
        self.up2 = Up(c * 8, c * 2, bilinear=True)   # (B, 2c, H/4, W/4)
        self.up3 = Up(c * 4, c, bilinear=True)       # (B, c, H/2, W/2)
        self.up4 = Up(c * 2, c, bilinear=True)       # (B, c, H, W)
        self.outc = OutConv(c, num_classes)          # (B, 5, H, W)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        # Tokenize H/16 feature map -> (B, hp*wp, embed_dim)
        z = self.patch_embed(x4)
        b, d, hp, wp = z.shape

        # Resize learned 2D positional grid so non-512x512 inputs work cleanly
        pos = self.pos_embed
        if pos.shape[-2:] != (hp, wp):
            pos = F.interpolate(pos, size=(hp, wp), mode="bicubic", align_corners=False)

        tokens = (z + pos).flatten(2).transpose(1, 2)  # (B, N, D)
        tokens = self.pos_drop(self.embed_norm(tokens))
        tokens = self.trans_norm(self.transformer(tokens))

        # Reshape tokens back to 2D grid -> (B, D, hp, wp)
        z_out = tokens.transpose(1, 2).reshape(b, d, hp, wp)
        x5 = self.bottleneck_proj(z_out)

        d1 = self.up1(x5, x4)
        d2 = self.up2(d1, x3)
        d3 = self.up3(d2, x2)
        d4 = self.up4(d3, x1)
        return self.outc(d4)
