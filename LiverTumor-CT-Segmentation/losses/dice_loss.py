"""Soft Dice loss and CE+Dice baseline loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class soft Dice loss (macro over classes present in the batch)."""

    def __init__(self, eps: float = 1.0, include_background: bool = True):
        super().__init__()
        self.eps = eps
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        num_classes = probs.shape[1]
        t = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        start = 0 if self.include_background else 1
        p = probs[:, start:]
        t = t[:, start:]
        dims = (0, 2, 3)
        inter = (p * t).sum(dim=dims)
        denom = p.sum(dim=dims) + t.sum(dim=dims)
        # Exclude classes absent from both prediction and target
        valid = denom > 0
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        if not valid.any():
            return p.sum() * 0.0
        return 1.0 - dice[valid].mean()


class CEDiceLoss(nn.Module):
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5,
                 eps: float = 1.0, class_weights: list[float] | None = None):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.class_weights = class_weights
        self.ce = nn.CrossEntropyLoss()
        self.dice = SoftDiceLoss(eps=eps)

    def forward(self, out, target: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        logits = out["logits"] if isinstance(out, dict) else out
        if self.class_weights:
            w = torch.tensor(self.class_weights, device=logits.device, dtype=logits.dtype)
            ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
        else:
            ce = self.ce(logits, target)
        return self.ce_weight * ce + self.dice_weight * self.dice(logits, target)
