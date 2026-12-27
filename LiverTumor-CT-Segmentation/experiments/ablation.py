"""Ablation study (A/B/C/D), small-lesion subgroup and paired statistical tests."""
from __future__ import annotations

import argparse
import json
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats

from config import ABLATION_MAP, EXPERIMENT_SPECS, ROOT, save_json
from experiments.compare_models import results_to_rows, write_csv


def load_results() -> dict:
    p = ROOT / "results" / "tables" / "E1_E5_comparison.json"
    if not p.exists():
        raise FileNotFoundError("Run compare_models.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def paired_stats(res: dict, e_a: str, e_b: str, split: str = "test") -> dict:
    pa = ROOT / "results" / EXPERIMENT_SPECS[e_a]["tag"] / split / "per_case.json"
    pb = ROOT / "results" / EXPERIMENT_SPECS[e_b]["tag"] / split / "per_case.json"
    if not pa.exists() or not pb.exists():
        return {}
    da = {x["case_id"]: x for x in json.loads(pa.read_text(encoding="utf-8"))["per_case"]}
    db = {x["case_id"]: x for x in json.loads(pb.read_text(encoding="utf-8"))["per_case"]}
    ids = sorted(set(da) & set(db))
    out = {"n_paired": len(ids), "pair": f"{e_a}_vs_{e_b}"}
    for key in ("tumor_dice", "tumor_recall", "tumor_precision"):
        col = key.replace("tumor_", "")
        va = np.array([da[i]["tumor"][col] for i in ids], dtype=float)
        vb = np.array([db[i]["tumor"][col] for i in ids], dtype=float)
        valid = ~(np.isnan(va) | np.isnan(vb))
        va, vb = va[valid], vb[valid]
        diff = vb - va
        try:
            w_p = float(stats.wilcoxon(diff).pvalue) if len(diff) > 5 and np.any(diff != 0) else float("nan")
        except Exception:  # noqa: BLE001
            w_p = float("nan")
        out[key] = {"mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "mean_diff": float(diff.mean()), "wilcoxon_p": w_p}
    for key in ("hd95_tumor_mm",):
        va = np.array([da[i][key] for i in ids], dtype=float)
        vb = np.array([db[i][key] for i in ids], dtype=float)
        valid = ~(np.isnan(va) | np.isnan(vb))
        va, vb = va[valid], vb[valid]
        diff = vb - va
        try:
            w_p = float(stats.wilcoxon(diff).pvalue) if len(diff) > 5 and np.any(diff != 0) else float("nan")
        except Exception:  # noqa: BLE001
            w_p = float("nan")
        out[key] = {"mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "mean_diff": float(diff.mean()), "wilcoxon_p": w_p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = load_results()
    rows = results_to_rows(res)
    by_exp = {r["exp"]: r for r in rows}
    abl_rows = []
    for a, e in ABLATION_MAP.items():
        r = dict(by_exp[e])
        r["ablation"] = a
        r["components"] = {"A": "baseline", "B": "+Focal Tversky", "C": "+Boundary", "D": "+FTL+Boundary"}[a]
        r["delta_tumor_dice_vs_A"] = r["test_tumor_dice"] - by_exp["E1"]["test_tumor_dice"]
        r["delta_tumor_recall_vs_A"] = r["test_tumor_recall"] - by_exp["E1"]["test_tumor_recall"]
        r["delta_hd95_vs_A"] = r["test_tumor_hd95"] - by_exp["E1"]["test_tumor_hd95"]
        r["delta_lesion_recall_vs_A"] = r["test_lesion_recall"] - by_exp["E1"]["test_lesion_recall"]
        abl_rows.append(r)
    write_csv(abl_rows, ROOT / "results" / "tables" / "ablation_A_D.csv")

    paired = {f"{a}_vs_A": paired_stats(res, "E1", e, args.split) for a, e in ABLATION_MAP.items() if a != "A"}
    paired["E2_vs_E1"] = paired_stats(res, "E1", "E2", args.split)
    paired["E5_vs_E2"] = paired_stats(res, "E2", "E5", args.split)

    # Small-lesion subgroup summary from lesion-level results
    small = {}
    for e in EXPERIMENT_SPECS:
        les = res[e]["test"]["lesions"]
        small[e] = {
            "small_lesion_recall": les["small_lesion_recall"],
            "large_lesion_recall": les["large_lesion_recall"],
            "n_gt_small": les["n_gt_small"], "n_gt_large": les["n_gt_large"],
            "small_lesion": les["lesion_small"], "large_lesion": les["lesion_large"],
        }
    save_json({"ablation": abl_rows, "paired_stats": paired, "small_lesion_group": small},
              ROOT / "results" / "tables" / "ablation_and_subgroup.json")
    print("Ablation A-D (test):")
    for r in abl_rows:
        print(f"  {r['ablation']} ({r['components']}): tumorDice={r['test_tumor_dice']:.4f} "
              f"(Δ={r['delta_tumor_dice_vs_A']:+.4f}) recall={r['test_tumor_recall']:.4f} "
              f"HD95={r['test_tumor_hd95']:.2f}mm lesionRec={r['test_lesion_recall']:.3f} "
              f"smallLesionRec={small[r['exp']]['small_lesion_recall']:.3f}")
    print("Paired Wilcoxon p-values (tumor Dice vs A):")
    for k, v in paired.items():
        if "tumor_dice_mean" in v:
            print(f"  {k}: diff={v['tumor_dice_mean']['mean_diff']:+.4f}, p={v['tumor_dice_mean']['wilcoxon_p']:.4g}")


if __name__ == "__main__":
    main()
