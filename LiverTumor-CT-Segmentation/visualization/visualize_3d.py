"""3D orthographic visualization of real predicted liver/tumor masks for surgical navigation analysis."""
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

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--exp", default="E5")
    ap.add_argument("--out", default="results/figures/reconstruction_3d.png")
    args = ap.parse_args()
    tag = {"E1": "E1_UNet_CE_Dice", "E2": "E2_AttentionUNet_CE_Dice", "E3": "E3_UNet_CE_FTL",
           "E4": "E4_UNet_CE_Dice_Boundary", "E5": "E5_Proposed_CE_FTL_Boundary"}[args.exp]
    pred = np.load(ROOT / "results" / tag / "test" / "predictions" / f"{args.case_id}.npz")["pred"]
    gt = np.load(ROOT / "data" / "processed" / f"{args.case_id}_labels.npy", mmap_mode="r")
    meta = json.loads((ROOT / "data" / "processed" / f"{args.case_id}.json").read_text(encoding="utf-8"))
    sp = meta["spacing_crop"]  # (x, y, z)
    fig = plt.figure(figsize=(11, 6))
    for row, (vol, title) in enumerate([(gt, "Ground truth"), (pred, f"Prediction ({args.exp})")]):
        # axial MIP, coronal MIP, sagittal MIP (physical aspect ratio)
        ax = fig.add_subplot(2, 3, row * 3 + 1)
        ax.imshow((vol == 2).max(axis=0), cmap="Reds", aspect=sp[1] / sp[0])
        ax.set_title(f"{title}: tumor axial MIP")
        ax.axis("off")
        ax = fig.add_subplot(2, 3, row * 3 + 2)
        ax.imshow((vol == 2).max(axis=1), cmap="Reds", aspect=sp[2] / sp[0])
        ax.set_title("tumor coronal MIP")
        ax.axis("off")
        ax = fig.add_subplot(2, 3, row * 3 + 3)
        liver = (vol == 1).max(axis=2)
        tumor = (vol == 2).max(axis=2)
        rgb = np.stack([tumor.astype(float), liver.astype(float) * 0.6, np.zeros_like(liver, dtype=float)], axis=-1)
        ax.imshow(np.clip(rgb, 0, 1), aspect=sp[1] / sp[0])
        ax.set_title("liver(green)+tumor(red) axial")
        ax.axis("off")
    fig.suptitle(f"3D reconstruction view: {args.case_id} (spacing={sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f} mm)", fontsize=10)
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
