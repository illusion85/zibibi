"""Generate a clean U-Net / Attention U-Net / Boundary-Aware U-Net architecture diagram."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ROOT, get_experiment_cfg
from models.proposed_unet import build_model

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=fc, edgecolor="#334155", linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#0f172a")


def arrow(ax, p1, p2, color="#475569", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10,
                                 color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    params = {}
    for exp in ("E1", "E2", "E5"):
        m = build_model(get_experiment_cfg(exp))
        params[exp] = sum(p.numel() for p in m.parameters() if p.requires_grad)

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("2D U-Net / Attention U-Net / 边界感知 U-Net 网络结构示意图",
                 fontsize=13, fontweight="bold", pad=12)

    ch = [16, 32, 64, 128, 256]
    ys = [5.35, 4.15, 2.95, 1.75]  # Enc1..Enc4 (finest -> coarsest)
    h = 0.72
    cols = ["#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa"]

    # Input
    box(ax, 0.15, ys[0] + 0.12, 0.75, 0.5, "CT\n1×256×256", "#f1f5f9", fontsize=8)
    arrow(ax, (0.90, ys[0] + h / 2), (1.15, ys[0] + h / 2))

    # Encoder
    for i in range(4):
        box(ax, 1.15, ys[i], 1.35, h, f"Enc{i+1}\n{ch[i]} ch", cols[i])
        if i < 3:
            arrow(ax, (1.82, ys[i]), (1.82, ys[i + 1] + h), color="#64748b")
            ax.text(2.05, (ys[i] + ys[i + 1] + h) / 2, "MaxPool 2×2", fontsize=7, color="#64748b", va="center")
    # Bottleneck
    arrow(ax, (1.82, ys[3]), (3.55, 0.95), color="#64748b")
    box(ax, 3.55, 0.55, 1.7, 0.78, "Bottleneck\n256 ch", "#fde68a")

    # Decoder
    dx = 6.1
    for i in range(3, -1, -1):
        box(ax, dx, ys[i], 1.35, h, f"Dec{i+1}\n{ch[i]} ch", "#bbf7d0")
        # skip connection + AG
        arrow(ax, (2.50, ys[i] + h / 2), (dx, ys[i] + h / 2), color="#2563eb", lw=1.3)
        box(ax, 4.05, ys[i] + h / 2 - 0.16, 0.9, 0.32, "Attn Gate", "#fbcfe8", fontsize=7.5)
        ax.text(3.55, ys[i] + h / 2 - 0.28, "跳跃连接", fontsize=7, color="#2563eb", ha="center")
        if i < 3:
            arrow(ax, (dx + 0.68, ys[i + 1]), (dx + 0.68, ys[i] + h), color="#64748b")
            ax.text(dx + 0.85, (ys[i + 1] + ys[i] + h) / 2, "UpConv", fontsize=7, color="#64748b", va="center")
    arrow(ax, (5.25, 0.95), (dx + 0.68, ys[3]), color="#f59e0b", lw=1.3)

    # Heads
    box(ax, 8.15, 5.35, 1.75, 0.72, "分割头\n1×1 Conv", "#fed7aa")
    arrow(ax, (dx + 1.35, ys[0] + h / 2), (8.15, ys[0] + h / 2))
    box(ax, 10.55, 5.35, 2.3, 0.72, "3-class Logits\n(背景/肝脏/肿瘤)", "#fecaca")
    arrow(ax, (9.90, ys[0] + h / 2), (10.55, ys[0] + h / 2))

    box(ax, 8.15, 3.95, 1.75, 0.72, "边界分支\n3×3→ReLU→1×1", "#e9d5ff")
    arrow(ax, (dx + 1.35, ys[0] + h / 2 - 0.1), (8.15, 4.31), color="#7c3aed", lw=1.3, rad=-0.15)
    box(ax, 10.55, 3.95, 2.3, 0.72, "Boundary Logits\n(肿瘤形态学边界)", "#ddd6fe")
    arrow(ax, (9.90, 4.31), (10.55, 4.31), color="#7c3aed", lw=1.3)

    ax.text(1.15, 6.35, "编码器（收缩路径）", fontsize=9.5, color="#1e40af", fontweight="bold")
    ax.text(3.65, 6.35, "AG 仅用于 Attention U-Net", fontsize=9.5, color="#9d174d", fontweight="bold")
    ax.text(6.1, 6.35, "解码器（扩张路径）", fontsize=9.5, color="#166534", fontweight="bold")
    ax.text(8.15, 6.35, "辅助边界分支仅用于 E4/E5", fontsize=9.5, color="#6b21a8", fontweight="bold")
    ax.text(0.15, 0.15,
            f"实测参数量：U-Net (E1/E3) = {params['E1']:,}；"
            f"Attention U-Net (E2) = {params['E2']:,}；"
            f"边界感知 U-Net (E4/E5) = {params['E5']:,}",
            fontsize=9.5, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"))

    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out / "architecture.png")
    print("params:", params)


if __name__ == "__main__":
    main()
