"""Robustness evaluation under fixed, identical perturbations (no test-set tuning)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config import EXPERIMENT_SPECS, ROOT, get_experiment_cfg, save_json
from models.proposed_unet import build_model
from trainers.evaluator import evaluate_cases

PERTURBATIONS = ["original", "gaussian_noise", "contrast", "blur"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="E1,E2,E3,E4,E5")
    ap.add_argument("--perturbations", default=",".join(PERTURBATIONS))
    args = ap.parse_args()
    exps = [x.strip() for x in args.exps.split(",") if x.strip()]
    perts = [x.strip() for x in args.perturbations.split(",") if x.strip()]
    split_data = json.loads((ROOT / "data" / "splits" / "split.json").read_text(encoding="utf-8"))
    test_ids = split_data["splits"]["test"]

    rows = []
    all_summary = {}
    for exp in exps:
        cfg = get_experiment_cfg(exp)
        tag = EXPERIMENT_SPECS[exp]["tag"]
        ckpt = ROOT / "checkpoints" / tag / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        model = build_model(cfg)
        model.load_state_dict(torch_load(ckpt)["state_dict"])
        all_summary[exp] = {}
        for p in perts:
            out_dir = ROOT / "results" / "robustness" / exp / p
            s = evaluate_cases(model, test_ids, cfg, tag, split="test",
                               perturbation=p, out_dir=out_dir, save_nifti=False)
            all_summary[exp][p] = s
            ov = s["overlap"]
            rows.append({
                "exp": exp, "tag": tag, "perturbation": p,
                "liver_dice": ov["liver_dice_mean"], "tumor_dice": ov["tumor_dice_mean"],
                "tumor_dice_std": ov["tumor_dice_std"],
                "tumor_recall": ov["tumor_recall_mean"],
                "tumor_precision": ov["tumor_precision_mean"],
                "tumor_hd95_mm": s["hd95_tumor"]["hd95_mean_mm"],
                "lesion_recall": s["lesions"]["lesion_recall"],
                "delta_tumor_dice": ov["tumor_dice_mean"] - all_summary[exp][perts[0]]["overlap"]["tumor_dice_mean"],
            })
            print(f"[{exp}] {p}: tumorDice={ov['tumor_dice_mean']:.4f} "
                  f"Δ={rows[-1]['delta_tumor_dice']:+.4f} HD95={s['hd95_tumor']['hd95_mean_mm']:.2f}mm", flush=True)
        save_json(all_summary, ROOT / "results" / "tables" / "robustness.json")
        with open(ROOT / "results" / "tables" / "robustness.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    # Mean performance drop across the three perturbations for each model
    drop = {}
    for exp in exps:
        base = all_summary[exp]["original"]["overlap"]["tumor_dice_mean"]
        ds = [all_summary[exp][p]["overlap"]["tumor_dice_mean"] - base for p in perts if p != "original"]
        drop[exp] = {"base_tumor_dice": base, "mean_delta": float(np.mean(ds)),
                     "worst_delta": float(np.min(ds))}
    save_json(drop, ROOT / "results" / "tables" / "robustness_drop.json")
    print("Mean perturbation-induced tumor Dice change:")
    for e, d in drop.items():
        print(f"  {e}: {d['mean_delta']:+.4f} (worst {d['worst_delta']:+.4f})")


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu")


if __name__ == "__main__":
    main()
