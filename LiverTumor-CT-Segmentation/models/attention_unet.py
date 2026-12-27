"""Attention U-Net (Oktay et al., MICCAI 2018) with additive Attention Gates on skip connections."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import ConvBlock, UNet, count_parameters  # noqa: F401


class AttentionGate(nn.Module):
    """Additive attention gate: attenuates skip features using decoder gating signal.

    Given skip x (F_l) and gate g (F_{l+1} upsampled), both projected to F_int channels:
        q = ReLU(W_x x + W_g g + b)
        a = sigmoid(psi(q))
        x_att = a * x
    """
    def __init__(self, in_x: int, in_g: int, inter_ch: int):
        super().__init__()
        self.w_x = nn.Sequential(nn.Conv2d(in_x, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.w_g = nn.Sequential(nn.Conv2d(in_g, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor):
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        q = self.relu(self.w_x(x) + self.w_g(g))
        alpha = self.psi(q)
        return alpha * x, alpha


class AttentionUNet(nn.Module):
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
        self.gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            c_skip = ch * (2 ** i)
            c_g = ch * (2 ** (i + 1))
            # Both skip x and upsampled decoder gating signal have c_skip channels
            self.gates.append(AttentionGate(c_skip, c_skip, max(c_skip // 2, 8)))
            self.ups.append(nn.ConvTranspose2d(c_g, c_skip, 2, stride=2))
            self.decoders.append(ConvBlock(c_skip + c_skip, c_skip, dropout))
        self.seg_head = nn.Conv2d(ch, out_channels, 1)

    def forward(self, x):
        skips = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)
        h = self.bottleneck(h)
        for gate, up, dec, skip in zip(self.gates, self.ups, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            skip_att, _ = gate(skip, h)
            h = torch.cat([h, skip_att], dim=1)
            h = dec(h)
        return {"logits": self.seg_head(h)}
