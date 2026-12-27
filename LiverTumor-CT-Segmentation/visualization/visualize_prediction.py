"""Visualize real CT slice, ground truth, prediction and boundary overlay from saved predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ROOT
from datasets.preprocessing import hu_clip_normalize

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--exp", default="E5")
    ap.add_argument("--slice-idx", type=int, default=None)
    ap.add_argument("--out", default="results/figures/prediction_example.png")
    args = ap.parse_args()
    tag = {"E1": "E1_UNet_CE_Dice", "E2": "E2_AttentionUNet_CE_Dice", "E3": "E3_UNet_CE_FTL",
           "E4": "E4_UNet_CE_Dice_Boundary", "E5": "E5_Proposed_CE_FTL_Boundary"}[args.exp]
    imgs = np.load(ROOT / "data" / "processed" / f"{args.case_id}_images.npy", mmap_mode="r")
    labs = np.load(ROOT / "data" / "processed" / f"{args.case_id}_labels.npy", mmap_mode="r")
    meta = json.loads((ROOT / "data" / "processed" / f"{args.case_id}.json").read_text(encoding="utf-8"))
    pred_d = np.load(ROOT / "results" / tag / "test" / "predictions" / f"{args.case_id}.npz", allow_pickle=False)
    pred = pred_d["pred"]
    bnd = pred_d["boundary"] if "boundary" in pred_d else np.zeros_like(pred, dtype=np.float32)
    z = args.slice_idx if args.slice_idx is not None else int(np.argmax((labs == 2).sum(axis=(1, 2))))
    img = hu_clip_normalize(imgs[z], meta["hu_clip"], "minmax")
    gt = labs[z]
    p = pred[z]

    overlay = np.stack([img, img, img], axis=-1)
    # liver=green, tumor=red, predicted tumor=cyan outline
    overlay[gt == 1] = overlay[gt == 1] * 0.6 + np.array([0.0, 0.9, 0.2]) * 0.4
    overlay[gt == 2] = overlay[gt == 2] * 0.4 + np.array([1.0, 0.1, 0.1]) * 0.6
    overlay[p == 2] = overlay[p == 2] * 0.5 + np.array([0.0, 0.8, 1.0]) * 0.5
    if bnd[z].max() > 0:
        bm = bnd[z] > 0.5
        overlay[bm] = np.array([1.0, 1.0, 0.0])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("CT slice")
    axes[1].imshow(gt, cmap="tab10", vmin=0, vmax=2)
    axes[1].set_title("Ground truth (1=liver, 2=tumor)")
    axes[2].imshow(p, cmap="tab10", vmin=0, vmax=2)
    axes[2].set_title(f"Prediction ({args.exp})")
    axes[3].imshow(np.clip(overlay, 0, 1))
    axes[3].set_title("Overlay + boundary")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{args.case_id}, slice z={z} (ROI-resized grid)", fontsize=10)
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
