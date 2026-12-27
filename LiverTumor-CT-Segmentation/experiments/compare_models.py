"""Run E1-E5 classic model comparison under identical split/training/evaluation settings."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config import EXPERIMENT_SPECS, ROOT, get_experiment_cfg, save_json
from trainers.trainer import train_experiment


def results_to_rows(results: dict) -> list[dict]:
    rows = []
    for exp, r in results.items():
        t, v = r["test"], r["val"]
        ov, les, eff = t["overlap"], t["lesions"], t["efficiency"]
        rows.append({
            "exp": exp, "tag": r["tag"], "params": r["n_params"],
            "val_tumor_dice": ov["tumor_dice_mean"],  # placeholder overwritten below
            "test_liver_dice": ov["liver_dice_mean"], "test_liver_dice_std": ov["liver_dice_std"],
            "test_tumor_dice": ov["tumor_dice_mean"], "test_tumor_dice_std": ov["tumor_dice_std"],
            "test_liver_iou": ov["liver_iou_mean"], "test_tumor_iou": ov["tumor_iou_mean"],
            "test_liver_precision": ov["liver_precision_mean"], "test_tumor_precision": ov["tumor_precision_mean"],
            "test_liver_recall": ov["liver_recall_mean"], "test_tumor_recall": ov["tumor_recall_mean"],
            "test_liver_hd95": v["hd95_liver"]["hd95_mean_mm"],
            "test_tumor_hd95": v["hd95_tumor"]["hd95_mean_mm"],
            "test_lesion_recall": les["lesion_recall"],
            "test_lesion_precision": les["lesion_precision"],
            "sec_per_slice": eff["sec_per_slice_mean"],
            "case_infer_sec": eff["case_infer_sec_mean"],
            "peak_gpu_mem_mb": eff["peak_gpu_mem_mb"],
            "best_epoch": r["history"]["best_epoch"],
            "train_sec": r["history"]["total_train_sec"],
        })
    # fill proper val tumor dice
    for exp, r in results.items():
        for row in rows:
            if row["exp"] == exp:
                row["val_tumor_dice"] = r["val"]["overlap"]["tumor_dice_mean"]
    return rows


def write_csv(rows: list[dict], path) -> None:
    path = ROOT / path if not str(path).startswith(str(ROOT)) else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="E1,E2,E3,E4,E5")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    exps = [x.strip() for x in args.exps.split(",") if x.strip()]
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for exp in exps:
        tag = EXPERIMENT_SPECS[exp]["tag"]
        final_path = ROOT / "results" / "logs" / f"{tag}_final.json"
        if args.skip_existing and final_path.exists():
            d = __import__("json").loads(final_path.read_text(encoding="utf-8"))
            all_res[exp] = {"tag": tag, "n_params": d["n_params"], "val": d["val"],
                            "test": d["test"], "history": d["history"]}
            print(f"Loaded existing {exp}: {tag}", flush=True)
        else:
            cfg = get_experiment_cfg(exp)
            all_res[exp] = train_experiment(exp, cfg)
        rows = results_to_rows(all_res)
        write_csv(rows, out / "E1_E5_comparison.csv")
        save_json(all_res, out / "E1_E5_comparison.json")
        print(f"=== After {exp} ===", flush=True)
        for r in rows:
            print(f"  {r['exp']} {r['tag']}: test tumorDice={r['test_tumor_dice']:.4f} "
                  f"±{r['test_tumor_dice_std']:.4f} recall={r['test_tumor_recall']:.4f} "
                  f"HD95={r['test_tumor_hd95']:.2f} lesionRec={r['test_lesion_recall']:.3f}", flush=True)


if __name__ == "__main__":
    main()
