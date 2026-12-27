"""Plot real training loss and validation tumor Dice curves from saved history JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="E1_UNet_CE_Dice,E2_AttentionUNet_CE_Dice,E3_UNet_CE_FTL,E4_UNet_CE_Dice_Boundary,E5_Proposed_CE_FTL_Boundary")
    ap.add_argument("--out", default="results/figures/training_curves.png")
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for tag in tags:
        p = ROOT / "results" / "logs" / f"{tag}_history.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text(encoding="utf-8"))
        eps = [e["epoch"] for e in h["epochs"]]
        axes[0].plot(eps, [e["train_loss"] for e in h["epochs"]], label=tag.split("_")[0])
        axes[1].plot(eps, [e["val_tumor_dice"] for e in h["epochs"]], label=tag.split("_")[0])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("Training loss curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation tumor Dice (slice-level)")
    axes[1].set_title("Validation tumor Dice")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
