"""Unified CLI entry point for the LiverTumor-CT-Segmentation project."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import EXPERIMENT_SPECS, get_experiment_cfg
from datasets.preprocessing import prepare_all
from experiments.compare_models import main as compare_main
from trainers.trainer import train_experiment


def main():
    ap = argparse.ArgumentParser(description="LiTS liver tumor CT segmentation course project")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="preprocess raw NIfTI -> processed ROI npz")
    sub.add_parser("split", help="create patient-level 70/15/15 split")
    p_train = sub.add_parser("train", help="train a single experiment")
    p_train.add_argument("--exp", required=True, choices=list(EXPERIMENT_SPECS.keys()))
    p_eval = sub.add_parser("compare", help="run E1-E5 comparison")
    p_eval.add_argument("--exps", default="E1,E2,E3,E4,E5")
    p_eval.add_argument("--skip-existing", action="store_true")
    sub.add_parser("ablation", help="ablation A-D + small-lesion + paired stats")
    sub.add_parser("robustness", help="robustness under fixed perturbations")
    sub.add_parser("figures", help="generate all real-result figures")

    args = ap.parse_args()
    if args.cmd == "prepare":
        from config import ROOT, load_config
        cfg = load_config("configs/base.yaml")
        prepare_all(ROOT / cfg["data"]["raw_dir"], ROOT / cfg["data"]["processed_dir"], cfg)
    elif args.cmd == "split":
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parent / "scripts" / "create_split.py"), run_name="__main__")
    elif args.cmd == "train":
        res = train_experiment(args.exp, get_experiment_cfg(args.exp))
        print(f"DONE {res['tag']}: test tumor Dice={res['test']['overlap']['tumor_dice_mean']:.4f}")
    elif args.cmd == "compare":
        sys.argv = ["compare_models.py", "--exps", args.exps] + (["--skip-existing"] if args.skip_existing else [])
        compare_main()
    elif args.cmd == "ablation":
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parent / "experiments" / "ablation.py"), run_name="__main__")
    elif args.cmd == "robustness":
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parent / "experiments" / "robustness.py"), run_name="__main__")
    elif args.cmd == "figures":
        import runpy
        root = Path(__file__).resolve().parent
        for s in ("visualization/plot_loss.py", "visualization/plot_metrics.py"):
            runpy.run_path(str(root / s), run_name="__main__")


if __name__ == "__main__":
    main()
