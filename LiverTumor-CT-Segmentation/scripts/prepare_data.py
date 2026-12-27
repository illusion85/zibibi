"""Preprocess raw LiTS NIfTI volumes into roi-cropped 2D-slice .npz archives."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT, load_config
from datasets.preprocessing import prepare_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    metas = prepare_all(ROOT / cfg["data"]["raw_dir"], ROOT / cfg["data"]["processed_dir"], cfg)
    print(f"Prepared {len(metas)} cases; total tumor-positive cases: "
          f"{sum(1 for m in metas if m['has_tumor'])}")


if __name__ == "__main__":
    main()
