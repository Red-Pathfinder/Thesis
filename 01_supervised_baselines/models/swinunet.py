"""Pure PyTorch Swin-UNet (shifted-window Transformer U-Net) for 5-class BCSS segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Split (B, H, W, C) into non-overlapping (num_windows * B, ws*ws, C) windows."""
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, c)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    """Reconstruct (B, H, W, C) from (num_windows * B, ws*ws, C) windows."""
    b = int(windows.shape[0] // ((h // window_size) * (w // window_size)))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class Mlp(nn.Module):
    """Two-layer GELU feed-forward block."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention with 2D relative position bias."""

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        num_rel = (2 * window_size - 1) * (2 * window_size - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(num_rel, num_heads))

        coords = torch.arange(window_size)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        coords_flat = torch.stack([grid_y, grid_x]).flatten(1)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", rel_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_dropout)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bw, n, c = x.shape
        qkv = self.qkv(x).reshape(bw, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            n, n, -1
        )
        attn = attn + rel_bias.permute(2, 0, 1).unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(bw // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = self.attn_drop(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(bw, n, c)
        return self.proj_drop(self.proj(out))


class SwinTransformerBlock(nn.Module):
    """Single Swin Transformer block supporting dynamic padding and shifted windows."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim=dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def _compute_attn_mask(self, hp: int, wp: int, device: torch.device) -> torch.Tensor:
        img_mask = torch.zeros((1, hp, wp, 1), device=device)
        ws = self.window_size
        ss = self.shift_size
        h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt = 0
        for h_sl in h_slices:
            for w_sl in w_slices:
                img_mask[:, h_sl, w_sl, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, ws).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w, _ = x.shape
        shortcut = x
        x = self.norm1(x)

        ws = self.window_size
        pad_b = (ws - h % ws) % ws
        pad_r = (ws - w % ws) % ws
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = h + pad_b, w + pad_r

        do_shift = self.shift_size > 0 and min(hp, wp) > ws
        if do_shift:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._compute_attn_mask(hp, wp, x.device)
        else:
            shifted = x
            attn_mask = None

        windows = window_partition(shifted, ws)
        attn_windows = self.attn(windows, mask=attn_mask)
        shifted = window_reverse(attn_windows, ws, hp, wp)

        if do_shift:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted

        if pad_b > 0 or pad_r > 0:
            x = x[:, :h, :w, :].contiguous()

        x = shortcut + self.drop(x)
        return x + self.drop(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """4x4 patch partitioning and linear projection into channels-last tokens."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_b = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_r = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, pad_r, 0, pad_b))
        x = self.proj(x).permute(0, 2, 3, 1).contiguous()
        return self.norm(x)


class PatchMerging(nn.Module):
    """2x spatial downsampling with 2x channel expansion."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w, _ = x.shape
        if h % 2 == 1 or w % 2 == 1:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        return self.reduction(self.norm(x))


class PatchExpanding(nn.Module):
    """2x spatial upsampling with 2x channel reduction."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        x = self.expand(x)
        c_out = x.shape[-1] // 4
        x = x.view(b, h, w, 2, 2, c_out).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, h * 2, w * 2, c_out)
        return self.norm(x)


class SwinStage(nn.Module):
    """Stack of alternating W-MSA and SW-MSA blocks at one resolution."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class SwinUpStage(nn.Module):
    """Decoder stage: PatchExpanding, skip alignment/concat, linear fusion, and SwinStage."""

    def __init__(
        self,
        in_dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
    ) -> None:
        super().__init__()
        out_dim = in_dim // 2
        self.expand = PatchExpanding(in_dim)
        self.fuse = nn.Linear(in_dim, out_dim, bias=False)
        self.stage = SwinStage(
            dim=out_dim,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_up = self.expand(x_deep)
        hs, ws = x_skip.shape[1], x_skip.shape[2]
        hu, wu = x_up.shape[1], x_up.shape[2]
        if hu > hs or wu > ws:
            x_up = x_up[:, :hs, :ws, :]
        if hu < hs or wu < ws:
            x_up = F.pad(x_up, (0, 0, 0, max(0, ws - wu), 0, max(0, hs - hu)))
        x = torch.cat([x_skip, x_up], dim=-1)
        x = self.fuse(x)
        return self.stage(x)


class FinalPatchExpand(nn.Module):
    """4x spatial expansion and 1x1 projection back to (B, num_classes, H, W)."""

    def __init__(self, dim: int, patch_size: int, num_classes: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.expand = nn.Linear(dim, patch_size * patch_size * dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Conv2d(dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor, orig_h: int, orig_w: int) -> torch.Tensor:
        b, h, w, _ = x.shape
        p = self.patch_size
        x = self.expand(x).view(b, h, w, p, p, -1).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = self.norm(x.view(b, h * p, w * p, -1))
        x = self.head(x.permute(0, 3, 1, 2).contiguous())
        return x[:, :, :orig_h, :orig_w].contiguous()


class SwinUNet(nn.Module):
    """4-stage pure PyTorch Swin-UNet: (B, 3, H, W) -> (B, num_classes, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        patch_size: int = 4,
        embed_dim: int = 96,
        depths: tuple[int, ...] | list[int] = (2, 2, 2, 2),
        decoder_depths: tuple[int, ...] | list[int] = (2, 2, 2),
        num_heads: tuple[int, ...] | list[int] = (3, 6, 12, 24),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(depths) != 4 or len(num_heads) != 4 or len(decoder_depths) != 3:
            raise ValueError("Expected 4 encoder stages (depths, num_heads) and 3 decoder_depths.")

        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size=patch_size)

        # Encoder stages at H/4, H/8, H/16, H/32
        self.enc1 = SwinStage(embed_dim, depths[0], num_heads[0], window_size, mlp_ratio, dropout, attn_dropout)
        self.down1 = PatchMerging(embed_dim)
        self.enc2 = SwinStage(embed_dim * 2, depths[1], num_heads[1], window_size, mlp_ratio, dropout, attn_dropout)
        self.down2 = PatchMerging(embed_dim * 2)
        self.enc3 = SwinStage(embed_dim * 4, depths[2], num_heads[2], window_size, mlp_ratio, dropout, attn_dropout)
        self.down3 = PatchMerging(embed_dim * 4)
        self.bottleneck = SwinStage(embed_dim * 8, depths[3], num_heads[3], window_size, mlp_ratio, dropout, attn_dropout)

        # Decoder stages from H/32 -> H/16 -> H/8 -> H/4
        self.up3 = SwinUpStage(embed_dim * 8, decoder_depths[0], num_heads[2], window_size, mlp_ratio, dropout, attn_dropout)
        self.up2 = SwinUpStage(embed_dim * 4, decoder_depths[1], num_heads[1], window_size, mlp_ratio, dropout, attn_dropout)
        self.up1 = SwinUpStage(embed_dim * 2, decoder_depths[2], num_heads[0], window_size, mlp_ratio, dropout, attn_dropout)

        self.final_expand = FinalPatchExpand(embed_dim, patch_size=patch_size, num_classes=num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = x.shape[2], x.shape[3]
        x1 = self.enc1(self.patch_embed(x))
        x2 = self.enc2(self.down1(x1))
        x3 = self.enc3(self.down2(x2))
        x4 = self.bottleneck(self.down3(x3))

        d3 = self.up3(x4, x3)
        d2 = self.up2(d3, x2)
        d1 = self.up1(d2, x1)
        return self.final_expand(d1, orig_h, orig_w)


if __name__ == "__main__":
    net = SwinUNet(in_channels=3, num_classes=5, embed_dim=96, window_size=8, dropout=0.1)
    sample = torch.randn(2, 3, 512, 512)
    out = net(sample)
    params = sum(p.numel() for p in net.parameters())
    print(f"SwinUNet output: {tuple(out.shape)} | params: {params:,}")
