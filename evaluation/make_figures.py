# -*- coding: utf-8 -*-
"""根据评测结果生成报告用图表。

用法：
    python evaluation/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "evaluation" / "results"

BLUE, LIGHT, RED, GREY = "#064A9B", "#1268C4", "#C82026", "#8A94A6"


def load() -> tuple[dict, dict]:
    summary = json.loads((RES / "eval_summary.json").read_text(encoding="utf-8"))
    runs = {}
    for name in ("A", "B", "C"):
        p = RES / f"runs_{name}.jsonl"
        if p.exists():
            runs[name] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return summary, runs


def fig_metrics(summary: dict) -> None:
    rows = summary["table"]
    labels = [r["config"] for r in rows]
    metrics = [
        ("recall_at_5", "Retrieval Recall@5"),
        ("answer_coverage", "Answer Accuracy\n(要点覆盖)"),
        ("refusal_accuracy", "Refusal Accuracy\n(应拒答样本)"),
        ("cite_ratio", "引用覆盖句占比"),
    ]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    colors = [GREY, LIGHT, BLUE]
    for i, r in enumerate(rows):
        vals = [(r.get(k) or 0) for k, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=r["config"], color=colors[i % 3],
                      edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("得分", fontsize=10)
    ax.set_title("A/B/C 三组配置的检索与回答指标对比", fontsize=12, color=BLUE, pad=10)
    ax.axhline(1.0, color="#CCCCCC", lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8ECF2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig_metrics.png", bbox_inches="tight")
    plt.close(fig)
    print("已生成 fig_metrics.png")


def fig_category(runs: dict) -> None:
    if "C" not in runs:
        return
    rows = runs["C"]
    cats: dict[str, list] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)

    names = list(cats)
    refuse_rate, coverage = [], []
    for c in names:
        items = cats[c]
        ref = [1.0 if r["refused"] else 0.0 for r in items]
        refuse_rate.append(float(np.mean(ref)))
        cov = [r["coverage"] for r in items if r["coverage"] is not None]
        coverage.append(float(np.mean(cov)) if cov else 0.0)

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=200)
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, coverage, w, label="Answer Accuracy（可答样本）", color=BLUE)
    b2 = ax.bar(x + w / 2, refuse_rate, w, label="Refusal Rate", color=RED, alpha=0.85)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("比例", fontsize=10)
    ax.set_title("完整系统（配置 C）按问题类别的表现", fontsize=12, color=BLUE, pad=10)
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8ECF2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig_category.png", bbox_inches="tight")
    plt.close(fig)
    print("已生成 fig_category.png")


def fig_latency(runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=200)
    names, p50s, p95s = [], [], []
    for k in ("A", "B", "C"):
        if k not in runs:
            continue
        lat = sorted(r["latency_s"] for r in runs[k])
        names.append(k)
        p50s.append(float(np.median(lat)))
        p95s.append(lat[max(0, int(len(lat) * 0.95) - 1)])
    x = np.arange(len(names))
    ax.bar(x - 0.18, p50s, 0.36, label="p50", color=LIGHT)
    ax.bar(x + 0.18, p95s, 0.36, label="p95", color=BLUE)
    for i, (a, b) in enumerate(zip(p50s, p95s)):
        ax.text(i - 0.18, a + 0.1, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.18, b + 0.1, f"{b:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("端到端耗时 (s)", fontsize=10)
    ax.set_title("响应时间分布（预热后）", fontsize=12, color=BLUE, pad=10)
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8ECF2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig_latency.png", bbox_inches="tight")
    plt.close(fig)
    print("已生成 fig_latency.png")


if __name__ == "__main__":
    summary, runs = load()
    fig_metrics(summary)
    fig_category(runs)
    fig_latency(runs)
