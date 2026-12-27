"""Focal Tversky Loss for class-imbalanced medical image segmentation.

Tversky Index:  TI_c = (TP_c + eps) / (TP_c + alpha*FP_c + beta*FN_c + eps)
Focal Tversky:  L_FT = (1 - TI_c)^gamma
beta > alpha penalizes false negatives more heavily, improving recall of small lesions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 1.5,
                 eps: float = 1.0, class_weights: list[float] | None = None,
                 include_background: bool = True):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eps = eps
        self.include_background = include_background
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        C = probs.shape[1]
        t = F.one_hot(target, C).permute(0, 3, 1, 2).float()
        start = 0 if self.include_background else 1
        p, t = probs[:, start:], t[:, start:]
        dims = (0, 2, 3)
        tp = (p * t).sum(dim=dims)
        fp = (p * (1 - t)).sum(dim=dims)
        fn = ((1 - p) * t).sum(dim=dims)
        ti = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        losses = (1.0 - ti).clamp(min=0.0) ** self.gamma
        valid = (tp + fp + fn) > 0
        if not valid.any():
            return p.sum() * 0.0
        if self.class_weights is not None:
            w = torch.tensor(self.class_weights[start:], device=logits.device, dtype=losses.dtype)
            losses = losses * w
            return losses[valid].sum() / (w[valid].sum() + 1e-6)
        return losses[valid].mean()
