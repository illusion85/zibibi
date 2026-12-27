"""Unified loss factory for all E1-E5 / A-D experiments."""
from __future__ import annotations

import torch
import torch.nn as nn

from .boundary_loss import MorphologicalBoundaryLoss
from .dice_loss import CEDiceLoss, SoftDiceLoss
from .focal_tversky import FocalTverskyLoss


class CombinedLoss(nn.Module):
    """L = lambda_ce * L_CE + lambda_ft * L_FT + lambda_boundary * L_bnd (+ lambda_dice * L_Dice)."""

    def __init__(self, lambda_ce: float = 0.3, lambda_ft: float = 0.5,
                 lambda_boundary: float = 0.2, lambda_dice: float = 0.0,
                 alpha: float = 0.3, beta: float = 0.7, gamma: float = 1.5,
                 ce_class_weights: list[float] | None = None,
                 ft_class_weights: list[float] | None = None,
                 boundary_dice_weight: float = 0.5):
        super().__init__()
        self.lambda_ce = lambda_ce
        self.lambda_ft = lambda_ft
        self.lambda_boundary = lambda_boundary
        self.lambda_dice = lambda_dice
        self.ce_class_weights = ce_class_weights
        self.ce = nn.CrossEntropyLoss()
        self.ft = FocalTverskyLoss(alpha=alpha, beta=beta, gamma=gamma, class_weights=ft_class_weights)
        self.dice = SoftDiceLoss()
        self.boundary = MorphologicalBoundaryLoss(dice_weight=boundary_dice_weight)

    def forward(self, out: dict, target: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        logits = out["logits"]
        if self.ce_class_weights:
            w = torch.tensor(self.ce_class_weights, device=logits.device, dtype=logits.dtype)
            ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
        else:
            ce = self.ce(logits, target)
        total = self.lambda_ce * ce
        if self.lambda_ft > 0:
            total = total + self.lambda_ft * self.ft(logits, target)
        if self.lambda_dice > 0:
            total = total + self.lambda_dice * self.dice(logits, target)
        if self.lambda_boundary > 0 and "boundary_logits" in out:
            total = total + self.lambda_boundary * self.boundary(out["boundary_logits"], boundary)
        return total


def build_loss(cfg: dict) -> nn.Module:
    name = cfg["loss"]["name"]
    c = cfg["loss"]
    if name == "ce_dice":
        return CEDiceLoss(c.get("ce_weight", 0.5), c.get("dice_weight", 0.5),
                          c.get("dice_eps", 1.0), c.get("class_weights"))
    if name == "ce_ft":
        return CombinedLoss(lambda_ce=1.0, lambda_ft=c.get("ft_weight", 1.0),
                            lambda_boundary=0.0, alpha=c.get("alpha", 0.3),
                            beta=c.get("beta", 0.7), gamma=c.get("gamma", 1.5),
                            ce_class_weights=c.get("ce_class_weights"),
                            ft_class_weights=c.get("ft_class_weights"))
    if name == "ce_dice_boundary":
        return CombinedLoss(lambda_ce=c.get("ce_weight", 0.5), lambda_ft=0.0,
                            lambda_boundary=c.get("boundary_weight", 0.2),
                            lambda_dice=c.get("dice_weight", 0.5),
                            ce_class_weights=c.get("ce_class_weights"),
                            boundary_dice_weight=c.get("boundary_dice_weight", 0.5))
    if name == "combined":
        return CombinedLoss(**{k: v for k, v in c.items() if k != "name"})
    raise ValueError(f"Unknown loss: {name}")
