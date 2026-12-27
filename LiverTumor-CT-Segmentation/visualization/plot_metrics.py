"""Bar charts for real E1-E5 comparison, ablation, small-lesion subgroup and robustness."""
from __future__ import annotations

import argparse
import csv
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
plt.rcParams["axes.unicode_minus"] = False


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tbl = ROOT / "results" / "tables"

    comp = read_csv(tbl / "E1_E5_comparison.csv")
    labels = [r["exp"] for r in comp]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, title in zip(axes,
                              ["test_liver_dice", "test_tumor_dice", "test_tumor_recall"],
                              ["Liver Dice", "Tumor Dice", "Tumor Recall"]):
        v = [float(r[col]) for r in comp]
        s = [float(r["test_tumor_dice_std"] if col != "test_liver_dice" else r["test_liver_dice_std"]) for r in comp]
        bars = ax.bar(labels, v, yerr=s, capsize=3, color=["#5B8FF9", "#61DDAA", "#65789B", "#F6BD16", "#E8684A"])
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "E1_E5_bars.png", dpi=180)
    plt.close(fig)

    abl = read_csv(tbl / "ablation_A_D.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in zip(axes, ["test_tumor_dice", "test_tumor_hd95"],
                              ["Tumor Dice (A-D)", "Tumor HD95 / mm (A-D)"]):
        v = [float(r[col]) for r in abl]
        ax.bar([r["ablation"] for r in abl], v, color=["#5B8FF9", "#61DDAA", "#F6BD16", "#E8684A"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for i, val in enumerate(v):
            ax.text(i, val + (0.02 if "Dice" in title else max(v) * 0.02), f"{val:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "ablation_bars.png", dpi=180)
    plt.close(fig)

    rob = read_csv(tbl / "robustness.csv")
    perts = ["original", "gaussian_noise", "contrast", "blur"]
    pnames = ["Original", "Gaussian noise", "Contrast change", "Blur"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for exp in sorted({r["exp"] for r in rob}):
        sub = [r for r in rob if r["exp"] == exp]
        sub.sort(key=lambda r: perts.index(r["perturbation"]))
        ax.plot(pnames, [float(r["tumor_dice"]) for r in sub], marker="o", label=exp)
    ax.set_ylabel("Tumor Dice")
    ax.set_title("Robustness under identical CT perturbations")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out / "robustness_curves.png", dpi=180)
    plt.close(fig)

    sub = json.loads((tbl / "ablation_and_subgroup.json").read_text(encoding="utf-8"))["small_lesion_group"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    exps = list(sub.keys())
    x = np.arange(len(exps))
    w = 0.35
    ax.bar(x - w / 2, [sub[e]["small_lesion_recall"] for e in exps], w, label="Small (<1 cm3)")
    ax.bar(x + w / 2, [sub[e]["large_lesion_recall"] for e in exps], w, label="Large (>=1 cm3)")
    ax.set_xticks(x)
    ax.set_xticklabels(exps)
    ax.set_ylabel("Lesion-level recall")
    ax.set_title("Lesion recall by GT lesion volume (exploratory split)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "small_lesion_group.png", dpi=180)
    plt.close(fig)
    print("Saved metric figures to", out)


if __name__ == "__main__":
    main()
