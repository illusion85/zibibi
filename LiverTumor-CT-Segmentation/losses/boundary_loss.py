"""Morphological boundary supervision loss (auxiliary binary boundary prediction branch).

NOTE: This is a binary morphological boundary BCE + soft Dice loss, NOT the classic
Signed Distance Map (SDM) Boundary Loss of Kervadec et al. (2019).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MorphologicalBoundaryLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 0.5, eps: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, boundary_logits: torch.Tensor, boundary_target: torch.Tensor) -> torch.Tensor:
        if boundary_target.dim() == 3:
            boundary_target = boundary_target.unsqueeze(1)
        bce = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target)
        p = torch.sigmoid(boundary_logits)
        dims = (0, 2, 3)
        inter = (p * boundary_target).sum(dim=dims)
        denom = p.sum(dim=dims) + boundary_target.sum(dim=dims)
        dl = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        return self.bce_weight * bce + self.dice_weight * dl.mean()
