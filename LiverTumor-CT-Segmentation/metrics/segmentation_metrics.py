"""Overlap metrics: Dice, IoU, Precision, Recall with explicit empty-mask rules.

Empty-mask convention:
  - both GT and prediction empty  -> Dice=IoU=Precision=Recall=1.0, flagged `both_empty`
  - GT empty but prediction nonempty -> Dice=IoU=0.0, Precision=0.0, Recall=NaN
  - GT nonempty but prediction empty  -> Dice=IoU=Recall=Precision=0.0
Case-level mean = unweighted mean over cases (mean +/- std);
micro average = pooled sums across all cases before division;
macro average = mean over the foreground classes (liver, tumor).
"""
from __future__ import annotations

import numpy as np


def binary_overlap(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    if not g.any() and not p.any():
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0,
                "tp": tp, "fp": fp, "fn": fn, "both_empty": True}
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall,
            "tp": tp, "fp": fp, "fn": fn, "both_empty": False}


def case_overlap_metrics(pred: np.ndarray, gt: np.ndarray, num_classes: int = 3) -> dict:
    """Per-class and macro/micro overlap metrics for one 3D / 2D case."""
    out = {}
    for c, name in enumerate(["background", "liver", "tumor"][:num_classes]):
        out[name] = binary_overlap(pred == c, gt == c)
    fg = ["liver", "tumor"][:num_classes - 1]
    out["macro_dice"] = float(np.mean([out[n]["dice"] for n in fg]))
    out["macro_iou"] = float(np.mean([out[n]["iou"] for n in fg]))
    tp = sum(out[n]["tp"] for n in fg)
    fp = sum(out[n]["fp"] for n in fg)
    fn = sum(out[n]["fn"] for n in fg)
    denom = 2 * tp + fp + fn
    out["micro_dice"] = (2 * tp) / denom if denom > 0 else 1.0
    return out


def aggregate_overlap(per_case: list[dict], classes: tuple[str, ...] = ("liver", "tumor")) -> dict:
    """Compute case-level mean +/- std and micro-averaged metrics."""
    res = {}
    for c in classes:
        keys = ["dice", "iou", "precision", "recall"]
        vals = {k: np.array([x[c][k] for x in per_case], dtype=np.float64) for k in keys}
        for k in keys:
            v = vals[k]
            v = v[~np.isnan(v)]
            res[f"{c}_{k}_mean"] = float(v.mean()) if len(v) else float("nan")
            res[f"{c}_{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        tp = sum(x[c]["tp"] for x in per_case)
        fp = sum(x[c]["fp"] for x in per_case)
        fn = sum(x[c]["fn"] for x in per_case)
        res[f"{c}_tp"] = tp
        res[f"{c}_fp"] = fp
        res[f"{c}_fn"] = fn
        res[f"{c}_micro_dice"] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        res[f"{c}_micro_iou"] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        res[f"{c}_micro_precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        res[f"{c}_micro_recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    for k in ("macro_dice", "micro_dice"):
        v = np.array([x[k] for x in per_case], dtype=np.float64)
        res[f"{k}_mean"] = float(v.mean())
        res[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return res
