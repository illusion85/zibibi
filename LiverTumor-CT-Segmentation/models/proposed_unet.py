"""Proposed boundary-aware U-Net for imbalanced liver tumor segmentation.

Architecture is intentionally identical to the U-Net baseline except for an auxiliary
boundary prediction head attached to the finest decoder feature map. This isolates the
contribution of the loss functions and boundary supervision from architecture changes.
"""
from __future__ import annotations

import torch.nn as nn

from .unet import UNet


class ProposedBoundaryUNet(UNet):
    def __init__(self, in_channels: int = 1, out_channels: int = 3,
                 base_channels: int = 16, depth: int = 4, dropout: float = 0.0,
                 boundary_branch: bool = True):
        super().__init__(in_channels, out_channels, base_channels, depth, dropout,
                         boundary_branch=boundary_branch)


def build_model(cfg: dict) -> nn.Module:
    name = cfg["model"]["name"]
    kw = {k: v for k, v in cfg["model"].items() if k != "name"}
    if name == "unet":
        return UNet(**kw)
    if name == "attention_unet":
        from .attention_unet import AttentionUNet
        return AttentionUNet(**kw)
    if name == "proposed_unet":
        return ProposedBoundaryUNet(**kw)
    raise ValueError(f"Unknown model: {name}")
