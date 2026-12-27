"""Standard 2D U-Net for 3-class liver / tumor CT segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.insert(3, nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Encoder-decoder with skip connections; outputs (B, C, H, W) logits."""

    def __init__(self, in_channels: int = 1, out_channels: int = 3,
                 base_channels: int = 16, depth: int = 4, dropout: float = 0.0,
                 boundary_branch: bool = False):
        super().__init__()
        self.depth = depth
        self.boundary_branch = boundary_branch
        ch = base_channels
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        c_in = in_channels
        for i in range(depth):
            c_out = ch * (2 ** i)
            self.encoders.append(ConvBlock(c_in, c_out, dropout))
            self.pools.append(nn.MaxPool2d(2))
            c_in = c_out
        self.bottleneck = ConvBlock(ch * (2 ** (depth - 1)), ch * (2 ** depth), dropout)
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            c_up_in = ch * (2 ** i) + ch * (2 ** i)  # upsampled + skip
            c_up_out = ch * (2 ** i)
            self.ups.append(nn.ConvTranspose2d(ch * (2 ** (i + 1)), ch * (2 ** i), 2, stride=2))
            self.decoders.append(ConvBlock(c_up_in, c_up_out, dropout))
        self.seg_head = nn.Conv2d(ch, out_channels, 1)
        if boundary_branch:
            # Boundary head operates on the finest decoder feature map (ch channels)
            self.boundary_head = nn.Sequential(
                nn.Conv2d(ch, max(ch // 2, 8), 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(ch // 2, 8), 1, 1),
            )

    def forward(self, x):
        skips = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)
        h = self.bottleneck(h)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = dec(h)
        logits = self.seg_head(h)
        if self.boundary_branch:
            return {"logits": logits, "boundary_logits": self.boundary_head(h)}
        return {"logits": logits}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
