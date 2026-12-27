"""Train and evaluate a single experiment (E1-E5) from its YAML config."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import EXPERIMENT_SPECS, get_experiment_cfg
from trainers.trainer import train_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENT_SPECS.keys()))
    args = ap.parse_args()
    cfg = get_experiment_cfg(args.exp)
    res = train_experiment(args.exp, cfg)
    print(f"DONE {res['tag']}: params={res['n_params']} "
          f"test_liver_dice={res['test']['overlap']['liver_dice_mean']:.4f} "
          f"test_tumor_dice={res['test']['overlap']['tumor_dice_mean']:.4f}")


if __name__ == "__main__":
    main()
